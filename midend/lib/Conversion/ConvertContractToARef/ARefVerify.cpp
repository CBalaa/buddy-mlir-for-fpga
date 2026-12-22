//===- ARefVerify.cpp - Verify versions and completion edges --------------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "ARef/ARef.h"
#include "Analysis/ARefGemm.h"
#include "Analysis/ARefSchedule.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/DenseSet.h"

using namespace mlir;
namespace buddy::aref {
namespace {

Value storage(Value value) {
  while (auto view = value.getDefiningOp<ViewLikeOpInterface>())
    value = view.getViewSource();
  return value;
}

bool validGeneration(Value value, Block &block) {
  auto loop = dyn_cast<scf::ForOp>(block.getParentOp());
  if (!loop)
    return getConstantIntValue(value).value_or(-1) >= 0;
  auto index = value.getDefiningOp<arith::DivUIOp>();
  if (!index || index.getRhs() != loop.getStep())
    return false;
  auto offset = index.getLhs().getDefiningOp<arith::SubIOp>();
  return offset && offset.getLhs() == loop.getInductionVar() &&
         offset.getRhs() == loop.getLowerBound();
}

struct Channel {
  uint64_t readers = 0;
  Value generation, writer, ready;
  // A lease protects a backing allocation but publication only certifies the
  // exact views that a producer wrote. Two slices can share a root while
  // containing unrelated data.
  DenseSet<Value> tiles;
  DenseSet<Value> active;
  SmallVector<Value> returns;
  uint64_t acquired = 0;
  int64_t firstUse = -1, lastRead = -1;

  bool released() const {
    return !writer && ready && acquired == readers && active.empty();
  }
};

struct Borrow {
  Value ref;
  bool writer = false;
  DenseSet<Value> uses;
};

// Each token denotes the transitive closure of the effects on which it
// depends. Read leases depend on the publication token even if canonicalization
// has eliminated the redundant explicit token operand from a task.
struct Access {
  Value done;
  bool write;
};

class BlockState {
  DenseMap<Value, Channel> channels;
  DenseMap<Value, Borrow> leases;
  DenseMap<Value, Value> owners;
  DenseMap<Value, DenseSet<Value>> completed;
  DenseMap<Value, SmallVector<Access>> accesses;
  DenseSet<Value> pending;
  DenseSet<Value> freed;
  DenseSet<Value> earlyReads;
  Value carried;
  int64_t taskId = 0;

  DenseSet<Value> closure(ValueRange deps) {
    DenseSet<Value> effects;
    for (Value dep : deps) {
      if (auto reader = dep.getDefiningOp<GetEnterOp>())
        dep = reader.getReady();
      if (auto it = completed.find(dep); it != completed.end())
        effects.insert(it->second.begin(), it->second.end());
    }
    return effects;
  }

  void record(Value token, ValueRange deps) {
    auto &effects = completed[token];
    effects = closure(deps);
    effects.insert(token);
  }

  LogicalResult finish(Operation *op, Value lease, ValueRange done,
                       bool writer) {
    auto it = leases.find(lease);
    if (it == leases.end() || it->second.writer != writer)
      return op->emitError("unmatched or already returned ARef lease");
    Borrow &borrow = it->second;
    auto effects = closure(done);
    if (borrow.uses.empty() || !llvm::all_of(borrow.uses, [&](Value token) {
          return effects.contains(token);
        }))
      return op->emitError(writer ? "publication lacks write completion"
                                  : "return lacks last read completion");
    auto &channel = channels[borrow.ref];
    if (writer) {
      channel.writer = {};
      channel.ready = op->getResult(0);
      record(channel.ready, done);
    } else {
      channel.active.erase(lease);
      llvm::append_range(channel.returns, done);
    }
    leases.erase(it);
    return success();
  }

  LogicalResult task(Operation *op, ValueRange deps, Value done,
                     ValueRange inputs, ValueRange outputs) {
    record(done, deps);
    auto &effects = completed[done];
    DenseSet<Value> reads, writes;
    for (Value input : inputs)
      if (isa<MemRefType>(input.getType()))
        reads.insert(storage(input));
    for (Value output : outputs)
      writes.insert(storage(output));
    // While an argument is protected by a channel, accesses through
    // different arguments might bypass the required lease.
    Value external;
    for (const auto &owner : owners)
      if (isa<BlockArgument>(owner.first))
        external = owner.first;
    DenseSet<Value> allowed;
    for (Value dep : deps) {
      if (!isa<LeaseType>(dep.getType()))
        continue;
      auto it = leases.find(dep);
      if (it == leases.end())
        return op->emitError("task uses an expired ARef lease");
      Borrow &borrow = it->second;
      borrow.uses.insert(done);
      Channel &channel = channels[borrow.ref];
      if (borrow.writer) {
        if (writes.empty())
          return op->emitError("a writer must write a tile");
        for (Value output : outputs) {
          Value tile = storage(output);
          if (isa<BlockArgument>(tile) && llvm::any_of(writes, [&](Value v) {
                return isa<BlockArgument>(v) && v != tile;
              }))
            return op->emitError(
                "one writer cannot publish potentially aliasing arguments");
          if (owners.count(tile) && owners[tile] != borrow.ref)
            return op->emitError("overwriting a tile owned by another channel");
          channel.tiles.insert(output);
          owners[tile] = borrow.ref;
          allowed.insert(tile);
        }
      } else {
        bool used = false;
        for (Value published : channel.tiles) {
          Value tile = storage(published);
          if (writes.contains(tile))
            return op->emitError("read lease cannot overwrite its tile");
          if (llvm::is_contained(inputs, published)) {
            used = true;
            allowed.insert(tile);
          }
        }
        for (Value input : inputs)
          if (isa<MemRefType>(input.getType()) &&
              owners.lookup(storage(input)) == borrow.ref &&
              !channel.tiles.contains(input))
            return op->emitError("reader uses an unpublished tile view");
        if (!used)
          return op->emitError("reader does not consume its published tile");
        if (channel.firstUse < 0)
          channel.firstUse = taskId;
        channel.lastRead = taskId;
      }
    }
    // Inputs and init/output operands can name the same accumulator. All
    // external views may alias, including different function arguments.
    reads.insert(writes.begin(), writes.end());
    DenseMap<Value, bool> touched;
    for (Value tile : reads) {
      if (freed.contains(tile))
        return op->emitError("access after deallocation");
      if (owners.count(tile) && !allowed.contains(tile))
        return op->emitError("tile access without a live ARef lease");
      Value address = isa<BlockArgument>(tile) ? Value() : tile;
      touched[address] |= writes.contains(tile);
    }
    if (external && llvm::any_of(reads, [&](Value tile) {
          return isa<BlockArgument>(tile) && tile != external;
        }))
      return op->emitError("access may alias a live external ARef tile");
    for (auto [tile, write] : touched) {
      if (carried && !effects.contains(carried) &&
          (!tile || tile.getParentBlock() != op->getBlock())) {
        if (write)
          return op->emitError(
              "cross-iteration overwrite without a carried dependency");
        earlyReads.insert(tile);
      }
      auto &prior = accesses[tile];
      for (auto &access : prior)
        if ((write || access.write) && pending.contains(access.done) &&
            !effects.contains(access.done))
          return op->emitError(
              "missing completion dependency on a conflicting tile access");
      if (write)
        prior.clear();
      prior.push_back({done, write});
    }
    pending.insert(done);
    ++taskId;
    return success();
  }

  LogicalResult checkLoop(scf::ForOp loop) {
    if (!loop.getInductionVar().getType().isIndex() ||
        loop.getNumResults() != 1 ||
        !isa<TokenType>(loop.getResult(0).getType()) ||
        !loop.getConstantStep() ||
        !loop.getConstantStep()->isStrictlyPositive())
      return loop.emitError(
          "expected a positive-step ARef loop with one carried token");
    if (!channels.empty())
      return loop.emitError("cannot carry a channel across unsupported scopes");
    record(loop.getResult(0), loop.getInitArgs());
    auto &effects = completed[loop.getResult(0)];
    if (carried && !effects.contains(carried))
      return loop.emitError("missing carried loop initialization dependency");
    for (Value token : pending)
      if (!effects.contains(token))
        return loop.emitError("missing loop initialization dependency");
    BlockState body;
    body.freed = freed;
    if (failed(body.check(*loop.getBody(), loop.getRegionIterArg(0))))
      return failure();
    // A prefetch not ordered on the accumulator token must read storage
    // which is invariant throughout this loop. Summarize non-local effects
    // under the loop result so that e.g. a following free waits on the loop.
    for (auto &[tile, uses] : body.accesses) {
      if (tile && tile.getParentBlock() == loop.getBody())
        continue;
      auto writes = [](Access a) { return a.write; };
      auto &prior = accesses[tile];
      bool write = llvm::any_of(uses, writes);
      if (body.earlyReads.contains(tile)) {
        if (write || llvm::any_of(prior, [&](Access a) {
              return a.write && pending.contains(a.done);
            }))
          return loop.emitError(
              "prefetch depends on a pending or loop-carried write");
        earlyReads.insert(tile);
      }
      prior.push_back({loop.getResult(0), write});
    }
    pending.insert(loop.getResult(0));
    carried = loop.getResult(0);
    return success();
  }

public:
  LogicalResult check(Block &block, Value init = {}) {
    carried = init;
    if (init)
      completed[init].insert(init);
    auto loopScope = dyn_cast<scf::ForOp>(block.getParentOp());
    bool staged = loopScope && loopScope->hasAttr("aref.stages");
    bool sawConsumer = false;
    if (staged) {
      auto stages = loopScope->getAttrOfType<IntegerAttr>("aref.stages");
      if (!stages || !stages.getType().isSignlessInteger(64) ||
          stages.getInt() != 2)
        return loopScope.emitError("expected a two-stage ARef schedule");
    }
    for (Operation &op : block) {
      bool producer = isa<PutEnterOp, CopyOp, PutExitOp>(op);
      bool consumer =
          isa<GetEnterOp, ExecuteOp, GetExitOp, AwaitOp, DestroyOp>(op);
      if (staged && (producer || consumer)) {
        if (producer && sawConsumer)
          return op.emitError("prefetch must precede all stage-one tasks");
        sawConsumer |= consumer;
        auto stage = op.getAttrOfType<IntegerAttr>("aref.stage");
        if (!stage || !stage.getType().isSignlessInteger(64) ||
            stage.getInt() != (producer ? 0 : 1))
          return op.emitError("inconsistent ARef pipeline stage");
        if (producer && llvm::any_of(op.getOperands(), [&](Value v) {
              if (v == init)
                return true;
              auto *def = v.getDefiningOp();
              auto dep = def ? def->getAttrOfType<IntegerAttr>("aref.stage")
                             : IntegerAttr();
              return dep && !dep.getValue().isZero();
            }))
          return op.emitError("prefetch depends on a later pipeline stage");
      } else if (op.hasAttr("aref.stage")) {
        return op.emitError("ARef stage outside a scheduled task");
      }
      for (Value value : op.getOperands()) {
        if (isa<BaseMemRefType>(value.getType()) &&
            !isa<memref::DeallocOp, DeallocOp>(op) &&
            freed.contains(storage(value)))
          return op.emitError("access after deallocation");
        if (isa<LeaseType, TokenType, RefType>(value.getType())) {
          if (value.getParentBlock() != &block)
            return op.emitError("ARef value escapes its defining scope");
          if (isa<TokenType>(value.getType()) && !completed.count(value))
            return op.emitError("unknown ARef completion token");
          if (!isa_and_nonnull<ARefDialect>(op.getDialect()) &&
              !isa<scf::ForOp, scf::YieldOp>(op))
            return op.emitError(
                "ARef value escapes to an unsupported consumer");
        }
      }
      if (auto create = dyn_cast<CreateOp>(op)) {
        if (create.getReadersAttr().getInt() <= 0)
          return op.emitError("expected a positive reader count");
        channels[create.getRef()].readers = create.getReaders();
      } else if (auto put = dyn_cast<PutEnterOp>(op)) {
        auto it = channels.find(put.getRef());
        if (it == channels.end())
          return op.emitError("write on an unknown or destroyed channel");
        Channel &channel = it->second;
        if (!validGeneration(put.getGeneration(), block))
          return op.emitError(
              "expected a nonnegative normalized ARef generation");
        if (channel.generation) {
          if (!channel.released())
            return op.emitError("overwrite before all readers have returned");
          auto old = getConstantIntValue(channel.generation);
          auto next = getConstantIntValue(put.getGeneration());
          if (!old || !next || *old >= *next)
            return op.emitError("ARef generations must increase");
          // The next writer inherits all preceding read completions. Do
          // not clear pending effects globally: a get.exit is not an await.
          record(put.getLease(), channel.returns);
          for (Value tile : channel.tiles)
            owners.erase(storage(tile));
          channel.tiles.clear();
          channel.returns.clear();
        }
        channel.generation = put.getGeneration();
        channel.writer = put.getLease();
        channel.ready = {};
        channel.acquired = 0;
        leases[put.getLease()] = {put.getRef(), true, {}};
      } else if (auto publish = dyn_cast<PutExitOp>(op)) {
        if (failed(finish(&op, publish.getLease(), publish.getDone(), true)))
          return failure();
      } else if (auto get = dyn_cast<GetEnterOp>(op)) {
        auto it = channels.find(get.getRef());
        if (it == channels.end() || it->second.ready != get.getReady() ||
            it->second.generation != get.getGeneration())
          return op.emitError(
              "read must depend on the matching published generation");
        Channel &channel = it->second;
        if (++channel.acquired > channel.readers)
          return op.emitError("too many readers for this generation");
        channel.active.insert(get.getLease());
        leases[get.getLease()] = {get.getRef(), false, {}};
      } else if (auto release = dyn_cast<GetExitOp>(op)) {
        if (failed(finish(&op, release.getLease(), release.getDone(), false)))
          return failure();
      } else if (auto destroy = dyn_cast<DestroyOp>(op)) {
        auto it = channels.find(destroy.getRef());
        if (it == channels.end() || !it->second.released())
          return op.emitError(
              "channel destroyed without complete reader returns");
        auto create = destroy.getRef().getDefiningOp<CreateOp>();
        if (create->hasAttr("aref.first_use") ||
            create->hasAttr("aref.last_read")) {
          auto matches = [&](StringRef key, int64_t value) {
            auto attr = create->getAttrOfType<IntegerAttr>(key);
            return attr && attr.getType().isSignlessInteger(64) &&
                   attr.getInt() == value;
          };
          if (!matches("aref.first_use", it->second.firstUse) ||
              !matches("aref.last_read", it->second.lastRead))
            return create.emitError(
                "ARef lifetime disagrees with actual read tasks");
        }
        for (Value tile : it->second.tiles)
          owners.erase(storage(tile));
        channels.erase(it);
      } else if (auto copy = dyn_cast<CopyOp>(op)) {
        if (failed(task(&op, copy.getDeps(), copy.getDone(), copy.getSource(),
                        copy.getTarget())))
          return failure();
        if (carried && !owners.count(storage(copy.getTarget())) &&
            !completed[copy.getDone()].contains(carried))
          return op.emitError("writeback lacks loop completion");
        if (init && !owners.count(storage(copy.getTarget())))
          carried = copy.getDone();
      } else if (auto exec = dyn_cast<ExecuteOp>(op)) {
        auto body = cast<linalg::LinalgOp>(exec.getBody().front().front());
        if (failed(task(&op, exec.getDeps(), exec.getDone(),
                        body.getDpsInputs(), body.getDpsInits())))
          return failure();
        if (carried && !completed[exec.getDone()].contains(carried))
          return op.emitError("missing carried accumulator dependency");
        if (init)
          carried = exec.getDone();
      } else if (auto wait = dyn_cast<AwaitOp>(op)) {
        for (Value token : closure(wait.getTokens()))
          pending.erase(token);
      } else if (isa<memref::DeallocOp, DeallocOp>(op)) {
        Value tile = op.getOperand(0);
        if (tile.getParentBlock() != &block ||
            !tile.getDefiningOp<memref::AllocOp>())
          return op.emitError("expected deallocation of a local heap tile");
        // A deferred free covers only this tile. It never makes an unrelated
        // effect complete, even if both tiles are accessed by the same task.
        DenseSet<Value> after;
        if (auto retire = dyn_cast<DeallocOp>(op))
          after = closure(retire.getDone());
        if (owners.count(tile) || !freed.insert(tile).second ||
            llvm::any_of(accesses[tile], [&](const Access &access) {
              return pending.contains(access.done) &&
                     !after.contains(access.done);
            }))
          return op.emitError(
              "deallocation before completion of asynchronous accesses");
      } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (failed(checkLoop(loop)))
          return failure();
      } else if (auto yield = dyn_cast<scf::YieldOp>(op)) {
        if (!init || yield.getNumOperands() != 1 ||
            !completed[yield.getOperand(0)].contains(carried))
          return op.emitError("broken ARef completion backedge");
        for (Value token : closure(yield.getOperands()))
          pending.erase(token);
      } else if (isa<ViewLikeOpInterface>(op)) {
        if (!isMemoryEffectFree(&op) || op.getNumRegions())
          return op.emitError("expected a pure ARef tile view");
      } else if (isa<arith::DivUIOp, arith::SubIOp>(op)) {
        if (failed(checkIndexArithmetic(&op)))
          return failure();
      } else if (!isa<func::ReturnOp, memref::AllocOp, memref::AllocaOp,
                      arith::ConstantOp>(op)) {
        return op.emitError("unsupported synchronous operation in ARef scope");
      }
    }
    if (!channels.empty() || !leases.empty())
      return block.getParentOp()->emitError(
          "live channel or lease at scope exit");
    if (!pending.empty())
      return block.getParentOp()->emitError(
          "asynchronous effect not awaited at scope exit");
    return success();
  }
};

// Check the scope of optimization metadata and distinguish an invariant B
// slice from a different transfer that happens to reuse its destination.
LogicalResult verifyHints(func::FuncOp fn) {
  bool reuse = fn->hasAttr("aref.reuse_b");
  if (reuse && !fn->getAttrOfType<UnitAttr>("aref.reuse_b"))
    return fn.emitError("expected a unit attribute for ARef B reuse");
  bool foundB = false;
  auto check = fn.walk([&](Operation *op) {
    if ((op->hasAttr("aref.stages") && !isa<scf::ForOp>(op)) ||
        ((op->hasAttr("aref.prefetch") || op->hasAttr("aref.reuse_b")) &&
         op != fn.getOperation()) ||
        ((op->hasAttr("aref.first_use") || op->hasAttr("aref.last_read")) &&
         !isa<CreateOp>(op))) {
      op->emitError("unexpected ARef analysis attribute on this operation");
      return WalkResult::interrupt();
    }
    auto copy = dyn_cast<CopyOp>(op);
    bool fromB = copy && fn.getNumArguments() >= 2 &&
                 storage(copy.getSource()) == fn.getArgument(1);
    Attribute axis = op->getAttr("aref.invariant_axis");
    if ((axis &&
         (!reuse || !fromB || axis != StringAttr::get(fn.getContext(), "m"))) ||
        (reuse && fromB && !axis)) {
      op->emitError("ARef invariant axis must mark B transfers along M");
      return WalkResult::interrupt();
    }
    foundB |= fromB;
    return WalkResult::advance();
  });
  if (check.wasInterrupted())
    return failure();
  if (!reuse)
    return success();
  if (!foundB)
    return fn.emitError("ARef B reuse requires at least one B transfer");
  auto spec = analyzeGemm(fn);
  if (failed(spec))
    return failure();
  if (spec->m <= 1 || !spec->k)
    return fn.emitError(
        "ARef B reuse requires a non-empty reduction and multiple rows");
  return success();
}
} // namespace

LogicalResult verifyARef(func::FuncOp fn) {
  auto abi = fn.getFunctionType().walk([](Type type) {
    return isa<RefType, LeaseType, TokenType>(type) ? WalkResult::interrupt()
                                                    : WalkResult::advance();
  });
  if (abi.wasInterrupted())
    return fn.emitError("ARef values cannot cross the function ABI");
  if (fn.isExternal())
    return success();
  if (!llvm::hasSingleElement(fn.getBody()))
    return fn.emitError("ARef requires a structured single-block entry");
  bool scheduled = llvm::any_of(fn.getOps<scf::ForOp>(), [](scf::ForOp loop) {
    return loop->hasAttr("aref.stages");
  });
  if (scheduled || fn->hasAttr("aref.prefetch")) {
    auto amount = fn->getAttrOfType<IntegerAttr>("aref.prefetch");
    if (!scheduled || !amount || !amount.getType().isSignlessInteger(64) ||
        amount.getInt() != 1)
      return fn.emitError("ARef prefetch must be one for a scheduled loop");
  }
  if (failed(BlockState().check(fn.front())))
    return failure();
  if (failed(verifyHints(fn)))
    return failure();
  return fn->hasAttr("aref.schedule") ? verifyScheduled(fn) : success();
}

LogicalResult verifyARef(ModuleOp module) {
  for (Operation &op : *module.getBody()) {
    if (auto fn = dyn_cast<func::FuncOp>(op)) {
      if (failed(verifyARef(fn)))
        return failure();
      continue;
    }
    auto check = op.walk([](Operation *nested) {
      if (!isa_and_nonnull<ARefDialect>(nested->getDialect()))
        return WalkResult::advance();
      nested->emitError("ARef operations require a top-level func.func scope");
      return WalkResult::interrupt();
    });
    if (check.wasInterrupted())
      return failure();
  }
  return success();
}
} // namespace buddy::aref
