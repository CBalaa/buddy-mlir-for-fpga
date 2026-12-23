//===- ARefVerify.cpp - Three-layer static and protocol ARef verifier -----===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "ARef/ARef.h"
#include "Analysis/ARefGemm.h"
#include "Analysis/ARefSimulator.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

using namespace mlir;

namespace buddy::aref {
namespace {

Value rootStorage(Value value) {
  while (auto view = value.getDefiningOp<ViewLikeOpInterface>())
    value = view.getViewSource();
  return value;
}

struct ActiveBorrow {
  Value ref;
  Value buffer;
  LeaseKind kind;
  DenseSet<Value> uses;
};

class StreamVerifier {
  WithOp stream;
  std::string resource;

  DenseMap<Value, ActiveBorrow> leases;
  DenseMap<Value, Value> bufferToLease;
  DenseSet<Value> knownChannelBuffers;
  DenseSet<Value> expiredLeases;

  DenseMap<Value, DenseSet<Value>> completed;
  DenseSet<Value> pendingExternal;
  DenseSet<Value> unobservedTasks;
  SmallVector<Value> carriedTokens;

  DenseSet<Value> closure(ValueRange deps) const {
    DenseSet<Value> effects;
    for (Value dep : deps) {
      auto it = completed.find(dep);
      if (it != completed.end())
        effects.insert(it->second.begin(), it->second.end());
    }
    return effects;
  }

  void recordToken(Value token, ValueRange deps) {
    auto &effects = completed[token];
    effects = closure(deps);
    effects.insert(token);
  }

  void markObserved(ValueRange tokens) {
    for (Value t : closure(tokens))
      unobservedTasks.erase(t);
  }

  LogicalResult checkPureArithmetic(Operation *op) {
    if (isa<arith::DivUIOp, arith::SubIOp>(op))
      return checkIndexArithmetic(op);
    if (auto div = dyn_cast<arith::DivSIOp>(op)) {
      if (getConstantIntValue(div.getRhs()) == 0)
        return op->emitError("division by zero constant in ARef stream");
    }
    if (auto rem = dyn_cast<arith::RemUIOp>(op)) {
      if (getConstantIntValue(rem.getRhs()) == 0)
        return op->emitError("remainder by zero constant in ARef stream");
    }
    return success();
  }

  LogicalResult checkCapability(Operation *op) {
    if (isa<CopyOp>(op)) {
      if (resource == "matrix" || resource == "vector")
        return op->emitOpError(
                   "aref.copy requires a copy-capable stream, got '")
               << resource << "'";
      return success();
    }
    auto exec = cast<ExecuteOp>(op);
    if (resource == "copy")
      return exec.emitOpError("aref.execute cannot run on a copy stream");
    for (Operation &inner : exec.getBody().front()) {
      if (isa<linalg::MatmulOp>(inner) && resource == "vector")
        return exec.emitOpError(
            "matrix contraction requires a matrix-capable stream");
      if (isa<linalg::GenericOp>(inner) && resource == "matrix")
        return exec.emitOpError(
            "elementwise generic requires a vector-capable stream");
    }
    return success();
  }

  LogicalResult finishLease(Operation *op, Value lease, ValueRange done,
                            LeaseKind expectedKind) {
    auto it = leases.find(lease);
    if (it == leases.end() || it->second.kind != expectedKind)
      return op->emitOpError("unmatched or already returned ARef lease");
    ActiveBorrow &borrow = it->second;
    DenseSet<Value> effects = closure(done);
    if (borrow.uses.empty() || !llvm::all_of(borrow.uses, [&](Value tok) {
          return effects.contains(tok);
        }))
      return op->emitOpError(expectedKind == LeaseKind::Read
                                 ? "return lacks last read completion"
                                 : "publication lacks write completion");
    markObserved(done);
    bufferToLease.erase(borrow.buffer);
    expiredLeases.insert(lease);
    leases.erase(it);
    return success();
  }

  LogicalResult verifyTask(Operation *op, ValueRange deps, Value done,
                           ValueRange inputs, ValueRange outputs) {
    if (failed(checkCapability(op)))
      return failure();

    for (Value dep : deps) {
      if (isa<buddy::aref::TokenType>(dep.getType()) && !completed.count(dep))
        return op->emitOpError("unknown ARef completion token");
      if (isa<buddy::aref::LeaseType>(dep.getType()) &&
          expiredLeases.contains(dep))
        return op->emitOpError("task uses an expired ARef lease");
    }

    recordToken(done, deps);
    unobservedTasks.insert(done);

    DenseSet<Value> readRoots, writeRoots;
    for (Value in : inputs)
      if (isa<BaseMemRefType>(in.getType()))
        readRoots.insert(rootStorage(in));
    for (Value out : outputs)
      if (isa<BaseMemRefType>(out.getType()))
        writeRoots.insert(rootStorage(out));

    DenseSet<Value> authorizedBuffers;
    for (Value dep : deps) {
      if (!isa<buddy::aref::LeaseType>(dep.getType()))
        continue;
      auto it = leases.find(dep);
      if (it == leases.end())
        return op->emitOpError("task uses an expired ARef lease");
      ActiveBorrow &borrow = it->second;
      borrow.uses.insert(done);
      authorizedBuffers.insert(borrow.buffer);

      if (borrow.kind == LeaseKind::Write) {
        if (!writeRoots.contains(borrow.buffer))
          return op->emitOpError("a writer must write its leased tile");
      } else if (borrow.kind == LeaseKind::Modify) {
        if (!writeRoots.contains(borrow.buffer))
          return op->emitOpError("modify lease must write its leased tile");
      } else {
        if (writeRoots.contains(borrow.buffer))
          return op->emitOpError("read lease cannot overwrite its tile");
        if (!readRoots.contains(borrow.buffer))
          return op->emitOpError("reader does not consume its published tile");
      }
    }

    DenseSet<Value> allRoots = readRoots;
    allRoots.insert(writeRoots.begin(), writeRoots.end());
    bool touchesExternalWrite = false;
    bool touchesLocalAlloca = false;

    for (Value r : allRoots) {
      if (knownChannelBuffers.contains(r)) {
        if (!authorizedBuffers.contains(r))
          return op->emitOpError("tile access without a live ARef lease");
      } else if (isa<BlockArgument>(r)) {
        if (writeRoots.contains(r))
          touchesExternalWrite = true;
      } else if (r.getDefiningOp<memref::AllocaOp>()) {
        touchesLocalAlloca = true;
      } else {
        return op->emitOpError("unexpected unmanaged memory root in ARef task");
      }
    }

    if (touchesExternalWrite || touchesLocalAlloca)
      pendingExternal.insert(done);

    return success();
  }

  LogicalResult checkLoop(scf::ForOp loop) {
    if (!loop.getInductionVar().getType().isIndex())
      return loop.emitOpError("expected index induction variable in ARef loop");
    if (auto step = getConstantIntValue(loop.getStep()); step && *step <= 0)
      return loop.emitOpError("expected positive step in ARef loop");
    for (Type resTy : loop.getResultTypes()) {
      if (!isa<buddy::aref::TokenType, IndexType, IntegerType>(resTy))
        return loop.emitOpError(
            "ARef loop may only carry tokens or integer/index scalars");
    }

    // Save outer state snapshot for loop body verification.
    auto savedLeases = leases;
    SmallVector<Value> loopTokenArgs;
    for (auto [arg, init] :
         llvm::zip(loop.getRegionIterArgs(), loop.getInitArgs())) {
      if (isa<buddy::aref::TokenType>(arg.getType())) {
        if (!completed.count(init))
          return loop.emitOpError("unknown initial token in ARef loop");
        markObserved(init);
        completed[arg] = completed[init];
        completed[arg].insert(arg);
        loopTokenArgs.push_back(arg);
      }
    }

    auto prevCarried = carriedTokens;
    carriedTokens = loopTokenArgs;
    if (failed(checkBlock(*loop.getBody(), /*isLoopBody=*/true)))
      return failure();
    carriedTokens = prevCarried;

    // Leases opened outside the loop must still be live; no lease opened inside
    // the loop may remain unreturned.
    if (leases.size() != savedLeases.size())
      return loop.emitOpError("unbalanced ARef lease enter/exit across loop");

    bool loopHasTasks = false;
    loop.getBody()->walk([&](Operation *nested) {
      if (isa<CopyOp, ExecuteOp>(nested))
        loopHasTasks = true;
    });
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    for (auto [res, init, yielded] : llvm::zip(
             loop.getResults(), loop.getInitArgs(), yield.getOperands())) {
      if (!isa<buddy::aref::TokenType>(res.getType()))
        continue;
      DenseSet<Value> yEffects = closure(yielded);
      // Match the corresponding iter_arg to detect broken token backedges.
      unsigned idx = cast<OpResult>(res).getResultNumber();
      BlockArgument iterArg = loop.getRegionIterArg(idx);
      if (!yEffects.contains(iterArg) || (loopHasTasks && yielded == iterArg))
        return yield.emitOpError("broken ARef completion backedge");
      markObserved(yielded);
      auto &resEffects = completed[res];
      resEffects = closure(init);
      for (Value e : yEffects)
        if (e != iterArg)
          resEffects.insert(e);
      resEffects.insert(res);
      if (llvm::any_of(yEffects,
                       [&](Value e) { return pendingExternal.contains(e); })) {
        for (Value e : yEffects)
          pendingExternal.erase(e);
        pendingExternal.insert(res);
      }
    }
    return success();
  }

  LogicalResult checkIf(scf::IfOp ifOp) {
    for (Type resTy : ifOp.getResultTypes()) {
      if (!isa<buddy::aref::TokenType, IndexType, IntegerType>(resTy))
        return ifOp.emitOpError(
            "ARef scf.if may only yield tokens or integer/index scalars");
    }
    if (ifOp.getNumResults() > 0 && ifOp.getElseRegion().empty())
      return ifOp.emitOpError(
          "ARef scf.if yielding tokens requires an else branch");

    auto savedLeases = leases;
    if (failed(checkBlock(ifOp.getThenRegion().front(), /*isLoopBody=*/false)))
      return failure();
    if (leases.size() != savedLeases.size())
      return ifOp.emitOpError("unbalanced ARef lease in scf.if then branch");
    auto thenYield =
        cast<scf::YieldOp>(ifOp.getThenRegion().front().getTerminator());

    scf::YieldOp elseYield;
    if (!ifOp.getElseRegion().empty()) {
      if (failed(
              checkBlock(ifOp.getElseRegion().front(), /*isLoopBody=*/false)))
        return failure();
      if (leases.size() != savedLeases.size())
        return ifOp.emitOpError("unbalanced ARef lease in scf.if else branch");
      elseYield =
          cast<scf::YieldOp>(ifOp.getElseRegion().front().getTerminator());
    }

    for (unsigned i = 0; i < ifOp.getNumResults(); ++i) {
      Value res = ifOp.getResult(i);
      if (!isa<buddy::aref::TokenType>(res.getType()))
        continue;
      Value ty = thenYield.getOperand(i);
      Value ey = elseYield.getOperand(i);
      markObserved({ty, ey});
      DenseSet<Value> tEff = closure(ty), eEff = closure(ey);
      auto &rEff = completed[res];
      for (Value v : tEff)
        if (eEff.contains(v))
          rEff.insert(v);
      rEff.insert(res);
      if (llvm::any_of(tEff,
                       [&](Value e) { return pendingExternal.contains(e); }) ||
          llvm::any_of(eEff,
                       [&](Value e) { return pendingExternal.contains(e); })) {
        for (Value e : tEff)
          pendingExternal.erase(e);
        for (Value e : eEff)
          pendingExternal.erase(e);
        pendingExternal.insert(res);
      }
    }
    return success();
  }

public:
  StreamVerifier(WithOp stream, std::string resource)
      : stream(stream), resource(std::move(resource)) {}

  bool hasUnawaitedEffects() const {
    return !pendingExternal.empty() || !unobservedTasks.empty();
  }

  LogicalResult checkBlock(Block &block, bool isLoopBody) {
    for (Operation &op : block) {
      // Scope check: tokens and leases must belong to this stream and cannot
      // be passed to arbitrary non-ARef/SCF ops.
      for (Value v : op.getOperands()) {
        if (isa<buddy::aref::LeaseType, buddy::aref::TokenType>(v.getType())) {
          Region *defReg = v.getParentRegion();
          if (!defReg || !stream->isAncestor(defReg->getParentOp()))
            return op.emitOpError("ARef value escapes its defining stream");
          if (isa<buddy::aref::TokenType>(v.getType()) &&
              defReg != block.getParent())
            return op.emitOpError("ARef value escapes its defining scope");
          if (!isa_and_nonnull<ARefDialect>(op.getDialect()) &&
              !isa<scf::ForOp, scf::IfOp, scf::YieldOp>(op))
            return op.emitOpError(
                "ARef value escapes to an unsupported consumer");
        }
      }

      if (auto put = dyn_cast<PutEnterOp>(op)) {
        if (put.getReaders()) {
          if (auto c = getConstantIntValue(put.getReaders()); c && *c <= 0)
            return put.emitOpError("expected positive ARef reader count");
        }
        knownChannelBuffers.insert(put.getBuffer());
        bufferToLease[put.getBuffer()] = put.getLease();
        leases[put.getLease()] = {
            put.getRef(), put.getBuffer(), LeaseKind::Write, {}};
        completed[put.getLease()].insert(put.getLease());
      } else if (auto mod = dyn_cast<ModifyEnterOp>(op)) {
        if (mod.getReaders()) {
          if (auto c = getConstantIntValue(mod.getReaders()); c && *c <= 0)
            return mod.emitOpError("expected positive ARef reader count");
        }
        knownChannelBuffers.insert(mod.getBuffer());
        bufferToLease[mod.getBuffer()] = mod.getLease();
        leases[mod.getLease()] = {
            mod.getRef(), mod.getBuffer(), LeaseKind::Modify, {}};
        completed[mod.getLease()].insert(mod.getLease());
      } else if (auto get = dyn_cast<GetEnterOp>(op)) {
        knownChannelBuffers.insert(get.getBuffer());
        bufferToLease[get.getBuffer()] = get.getLease();
        leases[get.getLease()] = {
            get.getRef(), get.getBuffer(), LeaseKind::Read, {}};
        completed[get.getLease()].insert(get.getLease());
      } else if (auto pub = dyn_cast<PutExitOp>(op)) {
        if (failed(finishLease(&op, pub.getLease(), pub.getDone(),
                               LeaseKind::Write)))
          return failure();
      } else if (auto mpub = dyn_cast<ModifyExitOp>(op)) {
        if (failed(finishLease(&op, mpub.getLease(), mpub.getDone(),
                               LeaseKind::Modify)))
          return failure();
      } else if (auto rel = dyn_cast<GetExitOp>(op)) {
        if (failed(finishLease(&op, rel.getLease(), rel.getDone(),
                               LeaseKind::Read)))
          return failure();
      } else if (auto copy = dyn_cast<CopyOp>(op)) {
        if (failed(verifyTask(&op, copy.getDeps(), copy.getDone(),
                              copy.getSource(), copy.getTarget())))
          return failure();
      } else if (auto exec = dyn_cast<ExecuteOp>(op)) {
        SmallVector<Value> ins, outs;
        for (Operation &inner : exec.getBody().front()) {
          if (auto linalgOp = dyn_cast<linalg::LinalgOp>(inner)) {
            llvm::append_range(ins, linalgOp.getDpsInputs());
            llvm::append_range(outs, linalgOp.getDpsInits());
          }
        }
        if (failed(verifyTask(&op, exec.getDeps(), exec.getDone(), ins, outs)))
          return failure();
      } else if (auto wait = dyn_cast<WaitOp>(op)) {
        for (Value tok : wait.getTokens())
          if (!completed.count(tok))
            return wait.emitOpError("unknown ARef completion token");
        markObserved(wait.getTokens());
        for (Value t : closure(wait.getTokens()))
          pendingExternal.erase(t);
      } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (failed(checkLoop(loop)))
          return failure();
      } else if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
        if (failed(checkIf(ifOp)))
          return failure();
      } else if (isa<scf::YieldOp>(op)) {
        continue;
      } else if (isa<ViewLikeOpInterface>(op)) {
        if (!isMemoryEffectFree(&op) || op.getNumRegions())
          return op.emitOpError("expected a pure ARef tile view");
      } else if (isa<memref::AllocaOp>(op)) {
        continue;
      } else if (op.getDialect() &&
                 (op.getDialect()->getNamespace() == "arith" ||
                  op.getDialect()->getNamespace() == "affine")) {
        if (!isMemoryEffectFree(&op) || failed(checkPureArithmetic(&op)))
          return failure();
      } else {
        return op.emitOpError(
            "unsupported synchronous operation in ARef stream");
      }
    }

    if (!isLoopBody && &block == &stream.getBody().front()) {
      if (!leases.empty())
        return stream.emitOpError("live channel or lease at scope exit");
    }
    return success();
  }
};

} // namespace

LogicalResult verifyARef(func::FuncOp fn) {
  auto abi = fn.getFunctionType().walk([](Type type) {
    return isa<buddy::aref::RefType, buddy::aref::LeaseType,
               buddy::aref::TokenType>(type)
               ? WalkResult::interrupt()
               : WalkResult::advance();
  });
  if (abi.wasInterrupted())
    return fn.emitError("ARef values cannot cross the function ABI");
  if (fn.isExternal())
    return success();
  if (!llvm::hasSingleElement(fn.getBody()))
    return fn.emitError("ARef requires a structured single-block entry");

  SmallVector<ProgramOp> programs;
  for (Operation &op : fn.front()) {
    if (auto prog = dyn_cast<ProgramOp>(op)) {
      programs.push_back(prog);
    } else if (isa<ViewLikeOpInterface>(op)) {
      if (!isMemoryEffectFree(&op) || op.getNumRegions())
        return op.emitOpError("expected pure view before aref.program");
    } else if (isa<arith::DivUIOp, arith::SubIOp>(op)) {
      if (failed(checkIndexArithmetic(&op)))
        return failure();
    } else if (!isa<arith::ConstantOp, func::ReturnOp>(op)) {
      return op.emitOpError(
          "expected operations inside an explicit 'aref.program' scope");
    }
  }

  if (programs.empty()) {
    // Only empty zero-trip GEMMs may omit aref.program.
    if (fn->hasAttr("aref.empty_zero"))
      return success();
    bool anyEmptyArg = llvm::any_of(fn.getArgumentTypes(), [](Type t) {
      auto mr = dyn_cast<MemRefType>(t);
      return mr && mr.hasStaticShape() &&
             llvm::is_contained(mr.getShape(), int64_t(0));
    });
    if (anyEmptyArg)
      return success();
    return fn.emitError("expected an 'aref.program' in ARef function");
  }
  if (programs.size() > 1)
    return fn.emitError("expected at most one 'aref.program' per function");

  ProgramOp program = programs.front();
  Machine machine;
  if (failed(parseMachineAttr(program, program.getMachine(), machine)))
    return failure();

  // Check channel creation/destruction balance in program scope.
  DenseSet<Value> liveChannels, destroyedChannels;
  for (Operation &op : program.getBody().front()) {
    if (auto create = dyn_cast<CreateOp>(op)) {
      liveChannels.insert(create.getRef());
    } else if (auto destroy = dyn_cast<DestroyOp>(op)) {
      if (!liveChannels.contains(destroy.getRef()) ||
          !destroyedChannels.insert(destroy.getRef()).second)
        return destroy.emitOpError(
            "destroy of unknown or already destroyed ARef channel");
    }
  }
  if (liveChannels.size() != destroyedChannels.size())
    return program.emitOpError("live channel or lease at scope exit");

  // Layer 2: Verify each issuer stream statically.
  SmallVector<WithOp> unawaitedStreams;
  for (auto stream : program.getBody().front().getOps<WithOp>()) {
    auto res = resolveStreamResource(stream, machine);
    if (failed(res))
      return failure();
    StreamVerifier sv(stream, *res);
    if (failed(sv.checkBlock(stream.getBody().front(), /*isLoopBody=*/false)))
      return failure();
    if (sv.hasUnawaitedEffects())
      unawaitedStreams.push_back(stream);
  }

  // Layer 3: Timing-independent cross-stream protocol, memory hazard & deadlock
  // check.
  SimulationResult simCheck;
  if (failed(simulateARefProgram(fn, simCheck, /*machineOverride=*/nullptr,
                                 /*tensors=*/nullptr,
                                 /*timingIndependentCheck=*/true)))
    return failure();

  if (!unawaitedStreams.empty())
    return unawaitedStreams.front().emitOpError(
        "asynchronous effect not awaited at scope exit");

  return success();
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
