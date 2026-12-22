//===- ConvertContractToARef.cpp - Build and erase ARef tasks -------------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "ARef/ARef.h"
#include "Analysis/ARefGemm.h"
#include "Analysis/KernelContract.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"

using namespace mlir;

namespace buddy::aref {
void registerARefOptimizationPasses();
namespace {

// Move the existing body instead of reconstructing its subviews. The only
// additional loop state is a completion token for the in-place accumulator.
scf::ForOp replaceLoop(scf::ForOp old, ValueRange init) {
  OpBuilder b(old);
  auto loop = scf::ForOp::create(b, old.getLoc(), old.getLowerBound(),
                                 old.getUpperBound(), old.getStep(), init,
                                 nullptr, old.getUnsignedCmp());
  loop->setDiscardableAttrs(old->getDiscardableAttrDictionary());
  old.getInductionVar().replaceAllUsesWith(loop.getInductionVar());
  old.getBody()->getTerminator()->erase();
  loop.getBody()->getOperations().splice(loop.getBody()->begin(),
                                         old.getBody()->getOperations());
  old.erase();
  return loop;
}

// Logical generations are computed from the trip index. In particular, a
// K offset stepping by 256 is never used directly as a ring-buffer index.
Value generationAt(OpBuilder &b, Operation *op) {
  Location loc = op->getLoc();
  auto mark = [&](auto value) -> Value {
    value->setAttr("aref.generation", b.getUnitAttr());
    return value;
  };
  if (auto loop = dyn_cast<scf::ForOp>(op->getParentOp())) {
    Value offset = mark(arith::SubIOp::create(b, loc, loop.getInductionVar(),
                                              loop.getLowerBound()));
    return mark(arith::DivUIOp::create(b, loc, offset, loop.getStep()));
  }
  return mark(arith::ConstantIndexOp::create(b, loc, 0));
}

struct Panel {
  Value ref;
  Value ready;
};

/// A producer is independent of the running sum only for a validated GEMM
/// whose local A/B storage is private. No global pointer disjointness is
/// assumed. All other work remains on the serial completion chain.
LogicalResult convertBlock(Block &block, Value &chain,
                           DenseSet<Value> &written) {
  OpBuilder b(block.getParentOp()->getContext());
  auto token = TokenType::get(b.getContext());
  auto lease = LeaseType::get(b.getContext());
  auto ref = RefType::get(b.getContext());
  // Associate each load with its next dot, rather than assigning a role
  // permanently to a value. Unrolled panels may exchange A/B scratch tiles.
  DenseMap<Operation *, StringRef> panels;
  linalg::MatmulOp next;
  for (Operation &op : llvm::reverse(block)) {
    if (auto dot = dyn_cast<linalg::MatmulOp>(op)) {
      next = dot;
    } else if (auto copy = dyn_cast<memref::CopyOp>(op); copy && next) {
      if (next.getInputs()[0] == copy.getTarget())
        panels[&op] = "A";
      if (next.getInputs()[1] == copy.getTarget())
        panels[&op] = "B";
    }
  }
  DenseMap<Value, Panel> available;
  Value generation;
  Value waited;
  for (Operation &op : llvm::make_early_inc_range(block)) {
    b.setInsertionPoint(&op);
    Location loc = op.getLoc();
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (!chain || loop.getNumResults())
        return loop.emitError("expected a single initialized accumulator");
      auto body = replaceLoop(loop, ValueRange{chain});
      Value backedge = body.getRegionIterArg(0);
      if (failed(convertBlock(*body.getBody(), backedge, written)))
        return failure();
      b.setInsertionPointToEnd(body.getBody());
      scf::YieldOp::create(b, loc, backedge);
      chain = body.getResult(0);
    } else if (auto copy = dyn_cast<memref::CopyOp>(op)) {
      SmallVector<Value> deps;
      auto role = panels.lookup(&op);
      Value writer, channel;
      if (!role.empty()) {
        if (!generation)
          generation = generationAt(b, &op);
        auto create = CreateOp::create(b, loc, ref, 1);
        create->setAttr("aref.role", b.getStringAttr(role));
        channel = create;
        writer = PutEnterOp::create(b, loc, lease, channel, generation);
        deps.push_back(writer);
        // A user-provided panel allocation outside the loop is shared by
        // all iterations. Preserve the backedge on writes to such storage.
        Value root = copy.getTarget();
        while (auto view = root.getDefiningOp<ViewLikeOpInterface>())
          root = view.getViewSource();
        // Carry the set across loop boundaries, including outer allocations
        // whose final use occurs in the loop and whose release follows it.
        bool shared =
            !written.insert(root).second || root.getParentBlock() != &block;
        if (chain && shared)
          deps.push_back(chain);
      } else if (chain) {
        deps.push_back(chain);
      }
      auto task = CopyOp::create(b, loc, token, copy.getSource(),
                                 copy.getTarget(), deps);
      task->setDiscardableAttrs(copy->getDiscardableAttrDictionary());
      if (channel) {
        auto publish = PutExitOp::create(b, loc, token, writer, task.getDone());
        available[copy.getTarget()] = {channel, publish};
      } else {
        chain = task;
      }
      copy.erase();
    } else if (auto payload = dyn_cast<linalg::LinalgOp>(op)) {
      SmallVector<Value> deps, readers;
      if (chain)
        deps.push_back(chain);
      for (Value operand : payload.getDpsInputs()) {
        auto it = available.find(operand);
        if (it == available.end())
          continue;
        Panel panel = it->second;
        auto get = GetEnterOp::create(b, loc, lease, panel.ref, generation,
                                      panel.ready);
        readers.push_back(get);
        deps.push_back(get);
        deps.push_back(panel.ready);
        available.erase(it);
      }
      auto task = ExecuteOp::create(b, loc, token, deps);
      Block *body = b.createBlock(&task.getBody());
      op.moveBefore(body, body->end());
      b.setInsertionPointAfter(task);
      chain = task;
      for (Value reader : readers) {
        GetExitOp::create(b, loc, reader, chain);
        DestroyOp::create(b, loc, reader.getDefiningOp<GetEnterOp>().getRef());
      }
    } else if (auto free = dyn_cast<memref::DeallocOp>(op);
               free && chain && written.contains(free.getMemref())) {
      // This private panel is no longer named after the dot. Retire the
      // allocation on completion so the next independent panel can start.
      auto retire = DeallocOp::create(b, loc, free.getMemref(), chain);
      retire->setDiscardableAttrs(free->getDiscardableAttrDictionary());
      free.erase();
    } else if (isa<memref::DeallocOp, func::ReturnOp>(op) && chain &&
               chain != waited) {
      AwaitOp::create(b, loc, chain);
      waited = chain;
    }
  }
  if (!available.empty())
    return block.getParentOp()->emitError("unconsumed panel producer");
  return success();
}

/// Erase consumers before their producers. The original operations in each
/// execute region retain affine maps, signedness and all scalar computations.
void lowerBlock(Block &block) {
  for (Operation &op : llvm::make_early_inc_range(llvm::reverse(block))) {
    OpBuilder b(&op);
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (loop.getNumResults() == 1 &&
          isa<TokenType>(loop.getResult(0).getType())) {
        loop.getBody()->getTerminator()->setOperands({});
        lowerBlock(*loop.getBody());
        replaceLoop(loop, {});
      } else {
        lowerBlock(*loop.getBody());
      }
    } else if (auto copy = dyn_cast<CopyOp>(op)) {
      auto sync = memref::CopyOp::create(b, op.getLoc(), copy.getSource(),
                                         copy.getTarget());
      sync->setDiscardableAttrs(copy->getDiscardableAttrDictionary());
      copy.erase();
    } else if (auto task = dyn_cast<ExecuteOp>(op)) {
      task.getBody().front().front().moveBefore(&op);
      task.erase();
    } else if (auto retire = dyn_cast<DeallocOp>(op)) {
      auto free = memref::DeallocOp::create(b, op.getLoc(), retire.getMemref());
      free->setDiscardableAttrs(retire->getDiscardableAttrDictionary());
      retire.erase();
    } else if (isa_and_nonnull<ARefDialect>(op.getDialect()) ||
               (isa<arith::ConstantOp, arith::SubIOp, arith::DivUIOp>(op) &&
                op.hasAttr("aref.generation") && op.use_empty())) {
      op.erase();
    }
  }
}

struct ConvertPass : PassWrapper<ConvertPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertPass)
  StringRef getArgument() const final { return "convert-contract-to-aref"; }
  StringRef getDescription() const final {
    return "Convert verified GEMM Contract v1 tasks into asynchronous tile "
           "channels";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<ARefDialect, arith::ArithDialect, scf::SCFDialect,
                    memref::MemRefDialect, linalg::LinalgDialect>();
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    // Existing tiled contracts retain their exact task graph. A verified
    // direct dot first acquires private panels and a fresh version graph.
    if (failed(module->hasAttr("contract.version")
                   ? prepareGemmTiles(module, 256)
                   : contract::verifyKernelContract(module)))
      return signalPassFailure();
    for (auto fn : module.getOps<func::FuncOp>()) {
      if (fn.isExternal())
        continue;
      Value chain;
      DenseSet<Value> written;
      if (failed(convertBlock(fn.front(), chain, written)))
        return signalPassFailure();
    }
    if (failed(verifyARef(module)))
      return signalPassFailure();
  }
};

struct VerifyPass : PassWrapper<VerifyPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyPass)
  StringRef getArgument() const final { return "aref-verify"; }
  StringRef getDescription() const final {
    return "Verify ARef versions, leases, completion dependencies and exit "
           "state";
  }
  void runOnOperation() override {
    if (failed(verifyARef(getOperation())))
      return signalPassFailure();
  }
};

struct SyncPass : PassWrapper<SyncPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SyncPass)
  StringRef getArgument() const final { return "lower-aref-to-sync"; }
  StringRef getDescription() const final {
    return "Expand ARef into a synchronous Linalg/MemRef host reference";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<memref::MemRefDialect>();
  }
  void runOnOperation() override {
    if (failed(verifyARef(getOperation())))
      return signalPassFailure();
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn.isExternal())
        continue;
      lowerBlock(fn.front());
      fn.walk([](Operation *op) {
        auto attrs = op->getDiscardableAttrDictionary();
        for (NamedAttribute attr : attrs) {
          // Empty outputs have no tasks from which to recover their ABI
          // and epilogue when the synchronous Contract is compiled again.
          StringRef name = attr.getName().getValue();
          if (name.starts_with("aref.") && name != "aref.empty_zero" &&
              name != "aref.empty_relu")
            op->removeAttr(attr.getName());
        }
      });
    }
  }
};
} // namespace

void registerARefPasses() {
  PassRegistration<ConvertPass>();
  PassRegistration<VerifyPass>();
  PassRegistration<SyncPass>();
  registerARefOptimizationPasses();
}
} // namespace buddy::aref
