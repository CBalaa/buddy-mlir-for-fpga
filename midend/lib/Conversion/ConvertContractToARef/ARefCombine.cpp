//===- ARefCombine.cpp - Coalesce private GEMM panel handoffs -------------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "ARef/ARef.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace buddy::aref {
namespace {

// Only skip view construction. In particular, never move an acquire across
// another channel's wait, a memory effect, or a control-flow boundary.
template <typename Op> Op nextOp(Operation *op) {
  auto *next = op->getNextNode();
  while (isa_and_nonnull<memref::SubViewOp, BufferOp>(next))
    next = next->getNextNode();
  return dyn_cast_or_null<Op>(next);
}

bool isPrivateView(Value value, Value slot) {
  while (auto view = value.getDefiningOp<memref::SubViewOp>()) {
    if (!value.hasOneUse())
      return false;
    value = view.getSource();
  }
  return value == slot && slot.hasOneUse();
}

// A channel may be used in multiple unrolled panels and in nested scf.for
// bodies. Pair each occurrence in its own block, never just one generation.
template <typename Enter, typename Exit> struct Handoff {
  Enter a, b;
  Exit endA, endB;

  bool matches(Value refA, Value refB, AsyncOpKind kind) const {
    auto check = [&](Enter enter, Exit exit, Value ref) {
      return enter && exit && enter.getRef() == ref && exit.getRef() == ref &&
             !enter.getStage() && !exit.getStage() &&
             enter.getToken().hasOneUse() &&
             exit.getToken() == enter.getToken() &&
             enter->getDiscardableAttrDictionary().empty() &&
             exit->getDiscardableAttrDictionary().empty() &&
             exit.getAsyncOps().size() == 1 &&
             cast<AsyncOpAttr>(exit.getAsyncOps()[0]).getValue() == kind;
    };
    return check(a, endA, refA) && check(b, endB, refB);
  }

  void rewrite(Value ref, ArrayRef<AsyncOpKind> arrivals,
               bool reverse = false) {
    OpBuilder builder(a);
    auto enter = Enter::create(builder, a.getLoc(), ref);
    a.getBuffers()[0].replaceAllUsesWith(enter.getBuffers()[reverse ? 1 : 0]);
    b.getBuffers()[0].replaceAllUsesWith(enter.getBuffers()[reverse ? 0 : 1]);
    builder.setInsertionPoint(endB);
    Exit::create(builder, endB.getLoc(), ref, enter.getToken(), arrivals);
    endA.erase();
    endB.erase();
    a.erase();
    b.erase();
  }
};

using Loads = Handoff<PutEnterOp, PutExitOp>;
using Reads = Handoff<GetEnterOp, GetExitOp>;

bool matchLoads(PutEnterOp first, Value refB, Loads &pair) {
  auto copyA = nextOp<memref::CopyOp>(first);
  if (!copyA || !isPrivateView(copyA.getTarget(), first.getBuffers()[0]))
    return false;
  auto endA = nextOp<PutExitOp>(copyA);
  if (!endA)
    return false;
  auto second = nextOp<PutEnterOp>(endA);
  if (!second || second.getRef() != refB)
    return false;
  auto copyB = nextOp<memref::CopyOp>(second);
  if (!copyB || !isPrivateView(copyB.getTarget(), second.getBuffers()[0]))
    return false;
  pair = {first, second, endA, nextOp<PutExitOp>(copyB)};
  return pair.matches(first.getRef(), refB, AsyncOpKind::DMALoad);
}

bool matchReads(GetEnterOp first, Value refB, Reads &pair) {
  auto second = nextOp<GetEnterOp>(first);
  if (!second || second.getRef() != refB)
    return false;
  auto dot = nextOp<linalg::MatmulOp>(second);
  if (!dot || !isPrivateView(dot.getInputs()[0], first.getBuffers()[0]) ||
      !isPrivateView(dot.getInputs()[1], second.getBuffers()[0]))
    return false;
  auto endA = nextOp<GetExitOp>(dot);
  if (!endA)
    return false;
  pair = {first, second, endA, nextOp<GetExitOp>(endA)};
  return pair.matches(first.getRef(), refB, AsyncOpKind::RVMMMA);
}

bool isPanel(CreateOp create, StringRef role) {
  if (!create || create.getBuffers().size() != 1 ||
      create->getDiscardableAttrDictionary().size() != 1)
    return false;
  auto label = create->getAttrOfType<StringAttr>("aref.role");
  auto slot = create.getRef().getType().getSlotType();
  return label && label.getValue() == role && slot.getRank() == 2 &&
         slot.getElementType().isSignlessInteger(8);
}

void tryCombine(CreateOp a) {
  CreateOp b;
  for (Operation *user : a.getRef().getUsers()) {
    if (auto get = dyn_cast<GetEnterOp>(user)) {
      if (auto other = nextOp<GetEnterOp>(get))
        b = other.getRef().getDefiningOp<CreateOp>();
      break;
    }
  }
  if (!isPanel(b, "B") || a->getBlock() != b->getBlock() ||
      a.getRef().getType().getDepth() != b.getRef().getType().getDepth())
    return;

  SmallVector<Loads> loads;
  SmallVector<Reads> reads;
  WithOp reader;
  for (Operation *user : a.getRef().getUsers()) {
    Operation *parent = user->getParentOp();
    while (isa<scf::ForOp>(parent))
      parent = parent->getParentOp();
    auto stream = dyn_cast<WithOp>(parent);
    if (!stream)
      return;
    if (auto get = dyn_cast<GetEnterOp>(user)) {
      if (reader && reader != stream)
        return;
      reader = stream;
      if (!matchReads(get, b.getRef(), reads.emplace_back()))
        return;
    } else if (!isa<PutEnterOp, PutExitOp, GetExitOp>(user)) {
      return;
    }
  }

  // Each matched enter and exit has one ref operand. Adjacency makes the
  // matches disjoint, so this also rules out extra B readers and aref.buffer
  // uses on either input. verifyARef guarantees a single producer stream.
  auto matchOrder = [&](Value first, Value second) {
    loads.clear();
    for (Operation *user : first.getUsers())
      if (auto put = dyn_cast<PutEnterOp>(user))
        if (!matchLoads(put, second, loads.emplace_back()))
          return false;
    size_t uses = 2 * (loads.size() + reads.size());
    return !loads.empty() && first.getNumUses() == uses &&
           second.getNumUses() == uses;
  };
  // Keep the scheduler's copy order even when it loads B before A.
  bool reverse = !matchOrder(a.getRef(), b.getRef());
  if (reads.empty() || (reverse && !matchOrder(b.getRef(), a.getRef())))
    return;

  OpBuilder builder(a->isBeforeInBlock(b) ? b : a);
  auto ab = CreateOp::create(builder, a.getLoc(),
                             ValueRange{a.getBuffers()[0], b.getBuffers()[0]});
  ab->setAttr("aref.role", builder.getStringAttr("AB"));
  // Both copies must complete. The same MMA retires both read leases.
  for (auto &pair : loads)
    pair.rewrite(ab.getRef(), {AsyncOpKind::DMALoad, AsyncOpKind::DMALoad},
                 reverse);
  for (auto &pair : reads)
    pair.rewrite(ab.getRef(), {AsyncOpKind::RVMMMA});
  a.erase();
  b.erase();
}

struct CombinePass : PassWrapper<CombinePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CombinePass)
  StringRef getArgument() const final { return "aref-combine"; }
  StringRef getDescription() const final {
    return "Combine private GEMM input channels before stage assignment";
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    // Physical mapping binds its plan to the original stream structure.
    if (module->hasAttr("bdl.mapped_from"))
      return;
    if (failed(verifyARef(module)))
      return signalPassFailure();
    SmallVector<CreateOp> candidates;
    module.walk([&](CreateOp create) {
      if (isPanel(create, "A"))
        candidates.push_back(create);
    });
    for (CreateOp a : candidates)
      tryCombine(a);
    if (failed(verifyARef(module)))
      return signalPassFailure();
  }
};

} // namespace

void registerARefCombinePass() { PassRegistration<CombinePass>(); }

} // namespace buddy::aref
