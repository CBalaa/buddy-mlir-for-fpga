//===- ARefOptimize.cpp - Logical channel and pipeline rewrites -----------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "ARef/ARef.h"
#include "Analysis/ARefGemm.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"

using namespace mlir;

namespace buddy::aref {
namespace {

/// A read lease already implies the generation's publication. A scalar
/// await is idempotent because tokens denote immutable completion events.
SmallVector<Value> simplify(ValueRange deps) {
  DenseSet<Value> seen;
  for (Value dep : deps)
    if (auto reader = dep.getDefiningOp<GetEnterOp>())
      seen.insert(reader.getReady());
  SmallVector<Value> result;
  for (Value dep : deps)
    if (seen.insert(dep).second)
      result.push_back(dep);
  return result;
}

void canonicalize(func::FuncOp fn) {
  fn.walk([](CopyOp task) {
    task.getDepsMutable().assign(simplify(task.getDeps()));
  });
  fn.walk([](ExecuteOp task) {
    task.getDepsMutable().assign(simplify(task.getDeps()));
  });
  fn.walk([](AwaitOp wait) {
    auto tokens = simplify(wait.getTokens());
    if (auto prior = dyn_cast_or_null<AwaitOp>(wait->getPrevNode()))
      llvm::erase_if(tokens, [&](Value t) {
        return llvm::is_contained(prior.getTokens(), t);
      });
    if (tokens.empty())
      wait.erase();
    else
      wait->setOperands(tokens);
  });
}

template <class OpT> OpT singleUser(Value value) {
  OpT result;
  for (auto user : value.getUsers()) {
    if (auto op = dyn_cast<OpT>(user)) {
      if (result)
        return {};
      result = op;
    }
  }
  return result;
}

struct Panel {
  CreateOp create;
  PutEnterOp put;
  CopyOp load;
  PutExitOp publish;
  GetEnterOp get;
  GetExitOp release;
  DestroyOp destroy;
};

/// As in NVWS, group channels by the users of their read leases. Restrict
/// fusion to two independent single-producer, single-consumer lifetimes.
bool matchPanel(GetEnterOp reader, ExecuteOp dot, Panel &p) {
  p.get = reader;
  p.create = reader.getRef().getDefiningOp<CreateOp>();
  p.publish = reader.getReady().getDefiningOp<PutExitOp>();
  if (!p.create || !p.publish || p.create.getReaders() != 1 ||
      p.publish.getDone().size() != 1)
    return false;
  p.put = singleUser<PutEnterOp>(reader.getRef());
  p.destroy = singleUser<DestroyOp>(reader.getRef());
  p.release = singleUser<GetExitOp>(reader.getLease());
  p.load = p.publish.getDone()[0].getDefiningOp<CopyOp>();
  return p.put && p.load && p.destroy && p.release &&
         p.put.getLease().hasNUses(2) &&
         llvm::is_contained(p.load.getDeps(), p.put.getLease()) &&
         p.get.getLease().hasNUses(2) && p.release.getDone().size() == 1 &&
         p.release.getDone()[0] == dot.getDone() &&
         llvm::all_of(p.publish.getReady().getUsers(), [&](Operation *user) {
           return user == reader || user == dot;
         });
}

void combine(func::FuncOp fn) {
  // The first op after a dot can be the lease return we erase below, e.g.
  // when copy order and matmul operand order differ. Finish the walk before
  // rewriting any neighbors so its early-increment iterator stays valid.
  SmallVector<ExecuteOp> consumers;
  fn.walk([&](ExecuteOp dot) { consumers.push_back(dot); });
  auto combinePanels = [&](ExecuteOp dot) {
    auto payload = dyn_cast<linalg::MatmulOp>(dot.getBody().front().front());
    if (!payload || payload.getInputs().size() != 2)
      return;
    SmallVector<GetEnterOp> readers;
    for (Value dep : dot.getDeps())
      if (auto reader = dep.getDefiningOp<GetEnterOp>())
        readers.push_back(reader);
    Panel left, right;
    if (readers.size() != 2 || !matchPanel(readers[0], dot, left) ||
        !matchPanel(readers[1], dot, right) || left.create == right.create ||
        left.get.getGeneration() != right.get.getGeneration())
      return;
    // Infer the two roles from the actual operands. Hand-written ARef need
    // not carry the converter's optional role annotations.
    auto inputs = payload.getInputs();
    if (left.load.getTarget() == right.load.getTarget() ||
        !llvm::is_contained(inputs, left.load.getTarget()) ||
        !llvm::is_contained(inputs, right.load.getTarget()))
      return;
    if (right.put->isBeforeInBlock(left.put))
      std::swap(left, right);
    if (!left.publish->isBeforeInBlock(right.publish) ||
        !right.publish->isBeforeInBlock(left.get) ||
        !right.publish->isBeforeInBlock(right.get))
      return;
    // If a user deallocates either tile as soon as its channel is
    // destroyed, both channels must be retired by that earlier point.
    if (right.destroy->isBeforeInBlock(left.destroy)) {
      left.release->moveBefore(right.release);
      left.destroy->moveBefore(right.destroy);
    }

    // One reserve dominates both copies. Publish only when both producers
    // are done, then return both tiles on the common consumer completion.
    left.create->setAttr("aref.role", StringAttr::get(fn.getContext(), "AB"));
    right.put.getLease().replaceAllUsesWith(left.put.getLease());
    left.publish->moveBefore(right.publish);
    left.publish.getDoneMutable().append(right.publish.getDone());
    right.publish.getReady().replaceAllUsesWith(left.publish.getReady());
    right.get.getLease().replaceAllUsesWith(left.get.getLease());
    dot.getDepsMutable().assign(simplify(dot.getDeps()));
    right.destroy.erase();
    right.release.erase();
    right.get.erase();
    right.publish.erase();
    right.put.erase();
    right.create.erase();
    fn->setAttr("aref.combined", UnitAttr::get(fn.getContext()));
  };
  for (ExecuteOp dot : consumers)
    combinePanels(dot);
}

// Coalescing is independent of storage residence. Preserve the role on the
// actual B copy, even when its publication shares a channel with A.
void reuse(func::FuncOp fn, const GemmSpec &spec) {
  if (!spec.k || spec.m <= 1)
    return;
  fn.walk([&](CopyOp copy) {
    Value source = copy.getSource();
    while (auto view = source.getDefiningOp<ViewLikeOpInterface>())
      source = view.getViewSource();
    // analyzeGemm proved each argument-1 transfer is a B panel. Follow the
    // source, since an unrolled kernel may alternate a destination's role.
    if (source != fn.getArgument(1))
      return;
    copy->setAttr("aref.invariant_axis", StringAttr::get(fn.getContext(), "m"));
    fn->setAttr("aref.reuse_b", UnitAttr::get(fn.getContext()));
  });
}

void lifetime(func::FuncOp fn) {
  OpBuilder b(fn);
  fn.walk([&](CreateOp create) {
    int64_t first = -1, last = -1, taskId = 0;
    for (Operation &op : *create->getBlock()) {
      if (!isa<ExecuteOp, CopyOp>(op))
        continue;
      for (Value dep : op.getOperands()) {
        if (auto reader = dep.getDefiningOp<GetEnterOp>()) {
          if (reader.getRef() == create.getRef()) {
            if (first < 0)
              first = taskId;
            last = taskId;
          }
        }
      }
      ++taskId;
    }
    create->setAttr("aref.first_use", b.getI64IntegerAttr(first));
    create->setAttr("aref.last_read", b.getI64IntegerAttr(last));
  });
}

/// The schedule is modulo a logical initiation interval of one. At issue
/// step t the stage-0 transfers of t precede the stage-1 dot of t-1. This
/// representation keeps a single K body and its accumulator SSA backedge.
/// The hardware planner later chooses physical depth and prologue/epilogue.
void schedule(func::FuncOp fn) {
  OpBuilder b(fn);
  fn.walk([&](scf::ForOp loop) {
    // An explicitly tiled input may use one shared staging allocation.
    // Such a copy has a true loop-carried dependence and cannot be moved
    // into the prefetch stage without first promoting the allocation.
    bool sawConsumer = false;
    for (Operation &op : *loop.getBody()) {
      if (isa<GetEnterOp, ExecuteOp, GetExitOp, AwaitOp, DestroyOp>(op))
        sawConsumer = true;
      if (!isa<PutEnterOp, CopyOp, PutExitOp>(op))
        continue;
      if (sawConsumer ||
          llvm::is_contained(op.getOperands(), loop.getRegionIterArg(0)))
        return;
    }
    loop->setAttr("aref.stages", b.getI64IntegerAttr(2));
    fn->setAttr("aref.prefetch", b.getI64IntegerAttr(1));
    for (Operation &op : *loop.getBody()) {
      if (isa<PutEnterOp, CopyOp, PutExitOp>(op))
        op.setAttr("aref.stage", b.getI64IntegerAttr(0));
      if (isa<GetEnterOp, ExecuteOp, GetExitOp, AwaitOp, DestroyOp>(op))
        op.setAttr("aref.stage", b.getI64IntegerAttr(1));
    }
  });
}

enum class Transform { Canonicalize, Combine, Reuse, Lifetime, Schedule, All };

template <Transform kind>
struct OptimizePass : PassWrapper<OptimizePass<kind>, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OptimizePass)
  StringRef getArgument() const final {
    switch (kind) {
    case Transform::Canonicalize:
      return "aref-canonicalize";
    case Transform::Combine:
      return "aref-combine";
    case Transform::Reuse:
      return "aref-reuse";
    case Transform::Lifetime:
      return "aref-lifetime";
    case Transform::Schedule:
      return "aref-schedule";
    case Transform::All:
      return "aref-optimize";
    }
    llvm_unreachable("unknown ARef pass");
  }
  StringRef getDescription() const final {
    switch (kind) {
    case Transform::Canonicalize:
      return "Simplify redundant ARef dependencies and waits";
    case Transform::Combine:
      return "Publish compatible A/B panel channels together";
    case Transform::Reuse:
      return "Identify B panels invariant across M tiles";
    case Transform::Lifetime:
      return "Compute first and last ARef read tasks";
    case Transform::Schedule:
      return "Schedule next-panel transfers across a GEMM backedge";
    case Transform::All:
      return "Optimize and schedule ARef channels";
    }
    llvm_unreachable("unknown ARef pass");
  }

  void runOnOperation() final {
    if (failed(verifyARef(this->getOperation())))
      return this->signalPassFailure();
    for (auto fn : this->getOperation().template getOps<func::FuncOp>()) {
      if (fn.isExternal())
        continue;
      if constexpr (kind == Transform::All || kind == Transform::Canonicalize)
        canonicalize(fn);
      if constexpr (kind == Transform::All || kind == Transform::Combine)
        combine(fn);
      if constexpr (kind == Transform::All || kind == Transform::Reuse ||
                    kind == Transform::Schedule) {
        auto spec = analyzeGemm(fn);
        if (failed(spec))
          return this->signalPassFailure();
        if constexpr (kind == Transform::All || kind == Transform::Reuse)
          reuse(fn, *spec);
      }
      if constexpr (kind == Transform::All || kind == Transform::Lifetime)
        lifetime(fn);
      if constexpr (kind == Transform::All || kind == Transform::Schedule)
        schedule(fn);
      if (failed(verifyARef(fn)))
        return this->signalPassFailure();
    }
  }
};
} // namespace

void registerARefOptimizationPasses() {
  PassRegistration<OptimizePass<Transform::Canonicalize>>();
  PassRegistration<OptimizePass<Transform::Combine>>();
  PassRegistration<OptimizePass<Transform::Reuse>>();
  PassRegistration<OptimizePass<Transform::Lifetime>>();
  PassRegistration<OptimizePass<Transform::Schedule>>();
  PassRegistration<OptimizePass<Transform::All>>();
}
} // namespace buddy::aref
