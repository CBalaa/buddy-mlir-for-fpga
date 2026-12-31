//===- ARefSoftwarePipeline.cpp - Pipeline structured GEMM DMA loops ------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "ARef/ARef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace buddy::aref {
namespace {

bool isIndexSetup(Operation *op) {
  return isa<arith::ConstantOp, arith::AddIOp, arith::MulIOp>(op);
}

bool isStaticLoop(scf::ForOp loop) {
  return loop && !loop.getNumResults() &&
         loop.getInductionVar().getType().isIndex() && !loop.getUnsignedCmp() &&
         loop->getDiscardableAttrDictionary().empty() &&
         getConstantIntValue(loop.getLowerBound()) == 0 &&
         getConstantIntValue(loop.getUpperBound()).value_or(0) > 1 &&
         getConstantIntValue(loop.getStep()) == 1;
}

// Match a complete, unstaged handoff. The only view on the external side
// must be the subview of a function argument (possibly transposed B).
template <typename Enter, typename Exit>
memref::SubViewOp matchTransfer(Operation *&cursor, Value argument,
                                AsyncOpKind kind) {
  auto enter = dyn_cast<Enter>(cursor);
  if (!enter || enter.getStage() || enter.getBuffers().size() != 1 ||
      !enter.getBuffers()[0].hasOneUse() || !enter.getToken().hasOneUse())
    return {};
  cursor = enter->getNextNode();
  while (isa<memref::SubViewOp>(cursor))
    cursor = cursor->getNextNode();
  auto copy = dyn_cast<memref::CopyOp>(cursor);
  if (!copy)
    return {};
  // The seed is cloned only for the prefetch. No SSA view may escape it
  // into the rest of the tile (e.g. reusing C's subview for a later store).
  for (Operation *op = enter->getNextNode(); op != cursor;
       op = op->getNextNode())
    if (!op->hasOneUse() || *op->getUsers().begin() != cursor)
      return {};
  auto exit = dyn_cast<Exit>(copy->getNextNode());
  if (!exit || exit.getStage() || exit.getToken() != enter.getToken() ||
      exit.getAsyncOps().size() != 1 ||
      cast<AsyncOpAttr>(exit.getAsyncOps()[0]).getValue() != kind)
    return {};
  Value external = copy.getSource(), local = copy.getTarget();
  if (kind == AsyncOpKind::DMAStore)
    std::swap(external, local);
  if (auto sub = local.getDefiningOp<memref::SubViewOp>())
    local = sub.getSource();
  auto view = external.getDefiningOp<memref::SubViewOp>();
  if (!view || local != enter.getBuffers()[0])
    return {};
  Value base = view.getSource();
  if (auto transpose = base.getDefiningOp<memref::TransposeOp>())
    base = transpose.getIn();
  if (base != argument)
    return {};
  cursor = exit->getNextNode();
  return view;
}

// For C == D the next load crosses the previous store. Require the same
// tile view on both sides and a full-tile stride along the pipelined axis.
bool disjointTiles(memref::SubViewOp c, memref::SubViewOp d, Value iv) {
  if (c.getSource() != d.getSource() ||
      !d.getSourceType().getLayout().isIdentity())
    return false;
  if (c.getStaticSizes() != d.getStaticSizes() ||
      c.getStaticStrides() != d.getStaticStrides() ||
      !llvm::equal(c.getMixedOffsets(), d.getMixedOffsets()))
    return false;
  for (auto [axis, offset] : llvm::enumerate(d.getMixedOffsets())) {
    auto v = dyn_cast<Value>(offset);
    if (!v || d.getStaticStrides()[axis] != 1)
      continue;
    auto mul = v.getDefiningOp<arith::MulIOp>();
    if (!mul || d.getStaticSizes()[axis] <= 0 ||
        getConstantIntValue(mul.getRhs()).value_or(0) <
            d.getStaticSizes()[axis])
      continue;
    auto add = mul.getLhs().getDefiningOp<arith::AddIOp>();
    if (add && add.getRhs() == iv && getConstantIntValue(add.getLhs()))
      return true;
  }
  return false;
}

// Recognize the innermost output loop of materializeStructuredLongKGemm.
// Each iteration submits [C], a counted A/B loop, [A/B tail], then one
// store. Leave the outer grid loops and separately sized fringe tiles intact.
// Custom loop metadata needs a separate update policy when splitting loops.
void pipelineTile(scf::ForOp tile, func::FuncOp fn) {
  if (!isStaticLoop(tile))
    return;
  Operation *first = &tile.getBody()->front();
  Operation *cursor = first;
  while (isIndexSetup(cursor))
    cursor = cursor->getNextNode();
  Operation *seed = cursor;
  auto load = [&](Operation *&op, unsigned index) {
    return matchTransfer<PutEnterOp, PutExitOp>(op, fn.getArgument(index),
                                                AsyncOpKind::DMALoad);
  };
  memref::SubViewOp c;
  if (isa<PutEnterOp>(cursor)) {
    c = load(cursor, 2);
    if (!c)
      return;
  }
  Operation *bounds = cursor;
  while (isIndexSetup(cursor))
    cursor = cursor->getNextNode();
  auto panels = dyn_cast<scf::ForOp>(cursor);
  if (!isStaticLoop(panels))
    return;
  auto pair = [&](Operation *&op) { return load(op, 0) && load(op, 1); };
  Operation *inner = &panels.getBody()->front();
  while (isIndexSetup(inner))
    inner = inner->getNextNode();
  if (!pair(inner) || !isa<scf::YieldOp>(inner))
    return;
  cursor = panels->getNextNode();
  if (isa<PutEnterOp>(cursor) && !pair(cursor))
    return;
  Operation *store = cursor;
  auto out = fn.getArguments().back();
  auto d =
      matchTransfer<GetEnterOp, GetExitOp>(cursor, out, AsyncOpKind::DMAStore);
  if (!d || !isa<scf::YieldOp>(cursor) ||
      (c && out == fn.getArgument(2) &&
       !disjointTiles(c, d, tile.getInductionVar())))
    return;

  // Rebuild only the DMA stream. The first A/B pair fits even a one-slot
  // ring once the previous tile's final dot retires. Moving more panels
  // here could block on ACC, whose release depends on this very store.
  OpBuilder b(tile);
  Location loc = tile.getLoc();
  auto clone = [&](Operation *start, Operation *end, IRMapping &map) {
    for (Operation *op = start; op != end; op = op->getNextNode())
      b.clone(*op, map);
  };
  auto prefetch = [&](Value iv) {
    IRMapping map;
    map.map(tile.getInductionVar(), iv);
    clone(first, panels, map);
    map.map(panels.getInductionVar(), tile.getLowerBound());
    clone(&panels.getBody()->front(), inner, map);
  };
  auto finish = [&](Value iv, bool hasNext) {
    IRMapping map;
    map.map(tile.getInductionVar(), iv);
    clone(first, seed, map);
    clone(bounds, panels, map);
    auto rest = cast<scf::ForOp>(b.clone(*panels, map));
    rest.setLowerBound(tile.getStep());
    clone(panels->getNextNode(), store, map);
    if (hasNext)
      prefetch(arith::AddIOp::create(b, loc, iv, tile.getStep()));
    clone(store, cursor, map);
  };

  Value last = arith::ConstantIndexOp::create(
      b, loc, *getConstantIntValue(tile.getUpperBound()) - 1);
  prefetch(tile.getLowerBound());
  auto steady =
      scf::ForOp::create(b, loc, tile.getLowerBound(), last, tile.getStep());
  b.setInsertionPointToStart(steady.getBody());
  finish(steady.getInductionVar(), true);
  b.setInsertionPoint(tile);
  finish(last, false);
  tile.erase();
}

struct SoftwarePipelinePass
    : PassWrapper<SoftwarePipelinePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SoftwarePipelinePass)
  StringRef getArgument() const final { return "aref-sw-pipeline"; }
  StringRef getDescription() const final {
    return "Prefetch the next structured GEMM tile before its predecessor's "
           "store";
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (module->hasAttr("bdl.mapped_from"))
      return;
    if (failed(verifyARef(module)))
      return signalPassFailure();
    module.walk([](ProgramOp program) {
      auto policy = program->getAttrOfType<StringAttr>("aref.pipeline");
      auto window = program->getAttrOfType<IntegerAttr>("aref.window");
      auto fn = program->getParentOfType<func::FuncOp>();
      // Split streams already allow a loader to progress before writeback.
      // This legacy rewrite moves copies within one combined DMA stream.
      if (llvm::any_of(program.getBody().front(), [](Operation &op) {
            auto stream = dyn_cast<WithOp>(op);
            return stream && stream.getEngine() == "storer";
          }))
        return;
      if (!policy || (policy != "both" && policy != "inter") || !window ||
          window.getInt() < 2 ||
          (fn.getNumArguments() != 3 && fn.getNumArguments() != 4))
        return;
      // Children are visited before a matched loop is replaced and erased.
      program.walk<WalkOrder::PostOrder>(
          [&](scf::ForOp loop) { pipelineTile(loop, fn); });
    });
    if (failed(verifyARef(module)))
      return signalPassFailure();
  }
};

} // namespace

void registerARefSoftwarePipelinePass() {
  PassRegistration<SoftwarePipelinePass>();
}

} // namespace buddy::aref
