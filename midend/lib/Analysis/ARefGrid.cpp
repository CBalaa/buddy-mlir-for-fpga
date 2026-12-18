//===- ARefGrid.cpp - Prove a Contract grid is a static GEMM ------------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "ARefGemmInternal.h"
#include "Analysis/KernelContract.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"
#include <array>

using namespace mlir;

namespace buddy::aref {
namespace {

// Prove address equalities for the entire launch. Coordinate coefficients
// are nonnegative, so the last iteration gives the exact signed upper bound.
// A dynamic offset accepted here can never wrap in an intermediate i32 op.
using Expr = std::array<int64_t, 4>; // pid_m, pid_n, K iteration, constant
struct Offsets {
  DenseMap<Value, Expr> known;
  Expr max{};

  bool record(Value value, Expr e) {
    Type type = value.getType();
    if (!type.isIndex() && !type.isSignlessInteger(32))
      return false;
    int64_t bound = 0;
    for (auto [term, last] : llvm::zip(e, max)) {
      int64_t product;
      if (term < 0 || llvm::MulOverflow(term, last, product) ||
          llvm::AddOverflow(bound, product, bound))
        return false;
    }
    if (!type.isIndex() && bound > INT32_MAX)
      return false;
    known[value] = e;
    return true;
  }

  bool derive(Operation &op) {
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      // Private padding may also use a scalar i8 zero.
      if (c.getType().isSignlessInteger(8))
        return true;
      if (!c.getType().isIndex() && !c.getType().isSignlessInteger(32))
        return false;
      auto v = getConstantIntValue(c.getResult());
      return v && record(c, {0, 0, 0, *v});
    }
    if (auto cast = dyn_cast<arith::IndexCastOp>(op))
      return known.count(cast.getIn()) && record(cast, known[cast.getIn()]);
    if (!isa<arith::AddIOp, arith::MulIOp>(op))
      return false;
    auto lhs = known.find(op.getOperand(0)), rhs = known.find(op.getOperand(1));
    if (lhs == known.end() || rhs == known.end())
      return false;
    Expr a = lhs->second, b = rhs->second, result;
    if (isa<arith::AddIOp>(op)) {
      for (unsigned i = 0; i < 4; ++i)
        if (llvm::AddOverflow(a[i], b[i], result[i]))
          return false;
    } else {
      auto constant = [](Expr e) { return !e[0] && !e[1] && !e[2]; };
      if (!constant(b))
        std::swap(a, b);
      if (!constant(b))
        return false;
      for (unsigned i = 0; i < 4; ++i)
        if (llvm::MulOverflow(a[i], b[3], result[i]))
          return false;
    }
    return record(op.getResult(0), result);
  }

  bool is(OpFoldResult offset, Expr expected) const {
    if (auto c = getConstantIntValue(offset))
      return expected == Expr{0, 0, 0, *c};
    auto value = dyn_cast<Value>(offset);
    return value && known.count(value) && known.lookup(value) == expected;
  }
};

// Only recognized memory effects may participate in the substitution. The
// region structure, typed operands and byte strides below supply the proof.
// Origin IDs and names are retained for diagnostics but never justify it.
using Tasks = SmallVector<Operation *>;
LogicalResult collect(Block &block, Offsets &offsets, Tasks &tasks) {
  for (Operation &op : block) {
    if (isa<memref::CopyOp, linalg::FillOp, linalg::MatmulOp, scf::ForOp,
            scf::IfOp>(op)) {
      tasks.push_back(&op);
    } else if (auto free = dyn_cast<memref::DeallocOp>(op)) {
      if (failed(checkDeallocation(free)))
        return failure();
    } else if (auto alloc = dyn_cast<memref::AllocOp>(op)) {
      if (!alloc.getType().hasStaticShape() ||
          alloc.getType().getMemorySpace() ||
          !alloc.getType().getLayout().isIdentity())
        return alloc.emitError("expected a private static grid buffer");
    } else if (!isa<memref::ReinterpretCastOp, memref::SubViewOp, arith::CmpIOp,
                    func::ReturnOp, scf::YieldOp>(op) &&
               !offsets.derive(op)) {
      return op.emitError(
          "unsupported grid operation or unproved address arithmetic");
    }
  }
  return success();
}

// A masked boundary is a top-left subview. The padding fill and the store
// must agree with the physical subview, including its zero offsets.
Value stripPrefix(Value v, int64_t valid, int64_t height, int64_t width) {
  if (valid == height)
    return v;
  auto view = v.getDefiningOp<memref::SubViewOp>();
  if (!view || view.getType().getRank() != 2 ||
      view.getStaticSizes() != ArrayRef<int64_t>{valid, width} ||
      view.getStaticOffsets() != ArrayRef<int64_t>{0, 0} ||
      view.getStaticStrides() != ArrayRef<int64_t>{1, 1})
    return {};
  return view.getSource();
}

struct Arm {
  int64_t tm, tn, tk, trips, valid;
  bool nk;
  linalg::MatmulOp dot;
  memref::CopyOp access[4]; // LHS, RHS, seed, writeback

  // Reconstruction uses one dot for both arms. Require the original source
  // identities to agree before retaining shared frontend provenance.
  bool sameOrigins(const Arm &other) const {
    for (auto [a, b] : llvm::zip(access, other.access))
      if (a->getAttrOfType<DictionaryAttr>("contract.access")
              .get("origin_id") !=
          b->getAttrOfType<DictionaryAttr>("contract.access").get("origin_id"))
        return false;
    return dot->getAttr("contract.compute") ==
               other.dot->getAttr("contract.compute") &&
           dot->getAttr("contract.provenance") ==
               other.dot->getAttr("contract.provenance") &&
           dot->getAttrOfType<DictionaryAttr>("contract.task") &&
           other.dot->getAttrOfType<DictionaryAttr>("contract.task") &&
           dot->getAttrOfType<DictionaryAttr>("contract.task")
                   .get("origin_id") ==
               other.dot->getAttrOfType<DictionaryAttr>("contract.task")
                   .get("origin_id");
  }
};

struct Grid {
  func::FuncOp fn;
  explicit Grid(func::FuncOp fn) : fn(fn) {}
  int64_t gm, gn;
  DenseSet<Value> buffers;
  Value rowId, colId;
  Offsets offsets;
  Arm full{};
  GemmSpec spec{};

  LogicalResult signature() {
    auto grid = fn->getAttrOfType<DenseI32ArrayAttr>("contract.grid");
    if (!grid || grid.size() != 3 || grid[0] <= 0 || grid[1] <= 0 ||
        grid[2] != 1 || fn.getNumArguments() < 5 || fn.getNumResults() ||
        fn.isExternal() || !llvm::hasSingleElement(fn.getBody()))
      return fn.emitError(
          "expected a static GEMM grid of shape [M tiles, N tiles, 1]");
    auto abi = fn->getParentOfType<ModuleOp>()->getAttrOfType<DictionaryAttr>(
        "contract.abi");
    if (!contract::hasEntryArgumentABI(fn) || !abi ||
        abi.get("args_disjoint") != BoolAttr::get(fn.getContext(), true))
      return fn.emitError("grid retile requires disjoint entry arguments and "
                          "no internal callers");
    gm = grid[0];
    gn = grid[1];
    offsets.max = {gm - 1, gn - 1, 0, 1};
    for (auto [index, arg] : llvm::enumerate(fn.getArguments())) {
      auto info =
          fn.getArgAttrOfType<DictionaryAttr>(index, "contract.program");
      if (index < 3) {
        auto t = dyn_cast<UnrankedMemRefType>(arg.getType());
        if (!t || t.getMemorySpace() ||
            !t.getElementType().isSignlessInteger(index < 2 ? 8 : 32) || info)
          return fn.emitError("grid ABI requires unranked A, B and C buffers");
        continue;
      }
      if (!info)
        return fn.emitError("grid scalar is missing contract.program");
      auto indexAttr = info.getAs<IntegerAttr>("axis");
      auto role = info.getAs<StringAttr>("role");
      if (!indexAttr || !role || !indexAttr.getType().isSignlessIntOrIndex() ||
          !indexAttr.getValue().isSignedIntN(64) || indexAttr.getInt() < 0 ||
          indexAttr.getInt() >= 3 ||
          (role.getValue() != "program_id" &&
           role.getValue() != "num_programs"))
        return fn.emitError("invalid grid argument role or axis");
      int64_t axis = indexAttr.getInt();
      bool pid = role.getValue() == "program_id";
      Expr e{};
      if (pid && axis < 2) {
        Value &v = axis == 0 ? rowId : colId;
        if (v)
          return fn.emitError("duplicate program_id argument");
        v = arg;
        e[axis] = 1;
      } else if (!pid) {
        e[3] = grid[axis];
      }
      if (!offsets.record(arg, e))
        return fn.emitError("expected i32 or index grid arguments");
    }
    if (!rowId || !colId)
      return fn.emitError("missing program_id for the row or column axis");
    return success();
  }

  LogicalResult checkArm(ArrayRef<Operation *> tasks, Offsets values, Arm &arm,
                         bool tail);
  LogicalResult analyze();
  void rewrite(GridOrigins &origins);
};

LogicalResult Grid::checkArm(ArrayRef<Operation *> tasks, Offsets values,
                             Arm &arm, bool tail) {
  auto reject = [&]() -> LogicalResult {
    return fn.emitError("expected exact grid loads of A, B, C, a signed dot "
                        "and a final C store");
  };
  if (tasks.empty() || !isa<memref::CopyOp>(tasks.back()))
    return reject();
  auto store = cast<memref::CopyOp>(tasks.back());
  arm.access[3] = store;
  tasks = tasks.drop_back();
  scf::ForOp loop;
  Tasks reduction;
  if (!tasks.empty() && (loop = dyn_cast<scf::ForOp>(tasks.back()))) {
    tasks = tasks.drop_back();
    Type ivType = loop.getInductionVar().getType();
    if (!ivType.isIndex() && !ivType.isSignlessInteger(32))
      return loop.emitError(
          "grid K loop requires an index or i32 induction variable");
    auto trips = getConstantIntValue(loop.getUpperBound());
    if (loop.getNumResults() ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1 || !trips || *trips <= 0)
      return loop.emitError("expected a unit-step zero-based grid K loop");
    arm.trips = *trips;
    values.max[2] = arm.trips - 1;
    if (!values.record(loop.getInductionVar(), {0, 0, 1, 0}) ||
        failed(collect(*loop.getBody(), values, reduction)))
      return loop.emitError("unproved grid reduction body");
  } else {
    arm.trips = 1;
    reduction.assign(tasks.begin(), tasks.end());
    tasks = {};
  }
  if (reduction.empty() ||
      !(arm.dot = dyn_cast<linalg::MatmulOp>(reduction.back())) ||
      !signedDot(arm.dot) || arm.dot.hasUserDefinedMaps())
    return reject();
  auto semantics = arm.dot->getAttrOfType<DictionaryAttr>("contract.compute");
  auto *ctx = fn.getContext();
  if (!semantics || semantics.get("kind") != StringAttr::get(ctx, "dot") ||
      semantics.get("signed") != BoolAttr::get(ctx, true) ||
      semantics.get("order") ||
      semantics.get("lhs") != StringAttr::get(ctx, "i8") ||
      semantics.get("rhs") != StringAttr::get(ctx, "i8") ||
      semantics.get("acc") != StringAttr::get(ctx, "i32"))
    return arm.dot.emitError("grid dot must declare signed i8 x i8 -> i32");
  Value tiles[] = {arm.dot.getInputs()[0], arm.dot.getInputs()[1],
                   arm.dot.getOutputs()[0]};

  for (unsigned i = 0; i < 3; ++i) {
    auto root = privateRoot(tiles[i]);
    auto type = dyn_cast<MemRefType>(tiles[i].getType());
    Block *scope = loop && i != 2 ? loop.getBody() : store->getBlock();
    if (!root || !buffers.insert(root).second ||
        root.getParentBlock() != scope || !type || !type.hasStaticShape() ||
        type.getRank() != 2 || type.getMemorySpace() ||
        type.getDimSize(0) <= 0 || type.getDimSize(1) <= 0)
      return arm.dot.emitError(
          "expected disjoint private grid tiles in their owning scope");
  }
  auto shape = [](Value tile) {
    return cast<MemRefType>(tile.getType()).getShape();
  };
  arm.tm = shape(tiles[2])[0];
  arm.tn = shape(tiles[2])[1];
  arm.tk = shape(tiles[0])[1];
  if (shape(tiles[0])[0] != arm.tm ||
      shape(tiles[1]) != ArrayRef<int64_t>{arm.tk, arm.tn})
    return reject();
  if (!isa<MemRefType>(store.getSource().getType()))
    return reject();
  auto stored = shape(store.getSource());
  if (stored.size() != 2 || stored[0] <= 0 || stored[0] > arm.tm ||
      stored[1] != arm.tn || tail != (stored[0] < arm.tm))
    return store.emitError(
        "grid writeback does not match the full or final row tile");
  arm.valid = stored[0];
  int64_t n, k, rowA, rowC, colB;
  if (llvm::MulOverflow(gn, arm.tn, n) ||
      llvm::MulOverflow(arm.trips, arm.tk, k) ||
      llvm::MulOverflow(arm.tm, k, rowA) ||
      llvm::MulOverflow(arm.tm, n, rowC) || llvm::MulOverflow(arm.tn, k, colB))
    return fn.emitError("grid offset overflow");

  // Only a full tile, or a zero-filled prefix on the final M block, can
  // be consumed. No other side effects may occur before the writeback.
  bool padded[3] = {};
  auto inputs = [&](ArrayRef<Operation *> ops,
                    bool inReduction) -> LogicalResult {
    for (Operation *op : ops) {
      if (auto fill = dyn_cast<linalg::FillOp>(op)) {
        if (!tail || fill.getOutputs().size() != 1)
          return reject();
        unsigned i = fill.getOutputs().front() == tiles[0] ? 0 : 2;
        if (!zeroFill(fill, tiles[i]) || padded[i] || arm.access[i] ||
            (loop && inReduction != (i != 2)))
          return fill.emitError("invalid grid tail zero padding");
        padded[i] = true;
        continue;
      }
      auto copy = dyn_cast<memref::CopyOp>(op);
      if (!copy)
        return reject();
      Value v = copy.getTarget();
      if (auto sub = v.getDefiningOp<memref::SubViewOp>())
        v = sub.getSource();
      unsigned i = v == tiles[0] ? 0 : v == tiles[1] ? 1 : 2;
      if (v != tiles[i] || arm.access[i] || (loop && inReduction != (i != 2)) ||
          (tail && i != 1 && !padded[i]))
        return copy.emitError(
            "grid panel must have one matching load after any padding");
      arm.access[i] = copy;
    }
    return success();
  };
  if (failed(inputs(tasks, false)) ||
      failed(inputs(ArrayRef(reduction).drop_back(), true)))
    return failure();

  for (unsigned i = 0; i < 4; ++i) {
    auto copy = arm.access[i];
    if (!copy)
      return reject();
    Value tile = tiles[std::min(i, 2U)];
    int64_t h = shape(tile)[0], w = shape(tile)[1];
    int64_t valid = i == 1 ? h : arm.valid;
    Value local = i == 3 ? copy.getSource() : copy.getTarget();
    Value ext = i == 3 ? copy.getTarget() : copy.getSource();
    int64_t extent[] = {valid, w};
    if (!isa<MemRefType>(ext.getType()) || !isa<MemRefType>(local.getType()) ||
        shape(ext) != ArrayRef<int64_t>(extent) ||
        shape(local) != ArrayRef<int64_t>(extent))
      return copy.emitError("expected an exact ranked grid slice");
    auto access = copy->getAttrOfType<DictionaryAttr>("contract.access");
    auto mask =
        access ? access.getAs<DictionaryAttr>("mask") : DictionaryAttr();
    auto region = mask ? mask.getAs<DenseI64ArrayAttr>("valid_shape")
                       : DenseI64ArrayAttr();
    if (!mask ||
        access.get("kind") != StringAttr::get(ctx, i == 3 ? "store" : "load") ||
        (access.get("other") &&
         (!isa<IntegerAttr>(access.get("other")) ||
          !cast<IntegerAttr>(access.get("other")).getValue().isZero())) ||
        mask.get("kind") !=
            StringAttr::get(ctx, valid == h ? "none" : "rectangular") ||
        (valid != h &&
         (!region || region.asArrayRef() != ArrayRef<int64_t>{valid, w})) ||
        stripPrefix(local, valid, h, w) != tile)
      return copy.emitError(
          "grid mask, padding or private slice disagrees with its boundary");
    auto base = stripPrefix(ext, valid, h, w);
    auto view = base ? base.getDefiningOp<memref::ReinterpretCastOp>()
                     : memref::ReinterpretCastOp();
    if (!view || view.getSource() != fn.getArgument(std::min(i, 2U)) ||
        view.getStaticSizes() != ArrayRef<int64_t>{h, w} ||
        !view.getStrides().empty())
      return copy.emitError("expected an exact grid boundary view");
    auto strides = view.getStaticStrides();
    if (i == 1)
      arm.nk = strides == ArrayRef<int64_t>{1, k};
    int64_t kStep = loop ? arm.tk : 0;
    Expr offset;
    if (i == 0) {
      offset = {rowA, 0, kStep, 0};
    } else if (i == 1) {
      int64_t linearStep;
      if (llvm::MulOverflow(kStep, n, linearStep))
        return copy.emitError("grid K stride overflows");
      offset =
          arm.nk ? Expr{0, colB, kStep, 0} : Expr{0, arm.tn, linearStep, 0};
    } else {
      offset = {rowC, arm.tn, 0, 0};
    }
    if ((i != 1 || !arm.nk) && strides != ArrayRef<int64_t>{i == 0 ? k : n, 1})
      return copy.emitError("grid view has an inconsistent physical stride");
    if (!values.is(view.getMixedOffsets().front(), offset))
      return copy.emitError(
          "grid offset does not cover the expected GEMM tile");
  }
  return success();
}

LogicalResult Grid::analyze() {
  if (failed(signature()))
    return failure();
  Tasks root;
  if (failed(collect(fn.front(), offsets, root)))
    return failure();
  int64_t last;
  if (root.size() == 1 && isa<scf::IfOp>(root.front())) {
    auto branch = cast<scf::IfOp>(root.front());
    auto cmp = branch.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt || gm < 2 ||
        cmp.getLhs() != rowId || getConstantIntValue(cmp.getRhs()) != gm - 1 ||
        branch.getNumResults() || branch.getElseRegion().empty())
      return branch.emitError(
          "grid branch must select exactly the final M tile");
    Tasks a, b;
    Offsets first = offsets, second = offsets;
    Arm tail{};
    if (failed(collect(branch.getThenRegion().front(), first, a)) ||
        failed(collect(branch.getElseRegion().front(), second, b)) ||
        failed(checkArm(a, first, full, false)) ||
        failed(checkArm(b, second, tail, true)))
      return failure();
    if (full.tm != tail.tm || full.tn != tail.tn || full.tk != tail.tk ||
        full.trips != tail.trips || full.nk != tail.nk ||
        !full.sameOrigins(tail))
      return branch.emitError(
          "grid arms disagree on layout, reduction or source identity");
    last = tail.valid;
  } else {
    if (failed(checkArm(root, offsets, full, false)))
      return failure();
    last = full.tm;
  }
  int64_t rows;
  if (llvm::MulOverflow(gm - 1, full.tm, rows) ||
      llvm::AddOverflow(rows, last, spec.m) ||
      llvm::MulOverflow(gn, full.tn, spec.n) ||
      llvm::MulOverflow(full.trips, full.tk, spec.k))
    return fn.emitError("grid shape overflows");
  // Check before creating ranked types or running the host launch wrapper.
  if (spec.m > INT64_MAX / 4 / spec.n || spec.m > INT64_MAX / spec.k ||
      spec.n > INT64_MAX / spec.k)
    return fn.emitError("grid buffer size overflows a signed offset");
  if (fn.walk([&](memref::AllocOp alloc) -> WalkResult {
          if (buffers.contains(alloc.getResult()))
            return WalkResult::advance();
          alloc.emitError("unexpected allocation outside the grid GEMM");
          return WalkResult::interrupt();
        }).wasInterrupted())
    return failure();
  spec.nk = full.nk;
  spec.inplace = true;
  return success();
}

// The disjoint grid programs partition D exactly once, in increasing K
// order within each program. Retile a whole-matrix dot using the same path
// as an ordinary ranked entry. Never reuse IDs from the grid scope graph.
void Grid::rewrite(GridOrigins &origins) {
  OpBuilder b(fn);
  Location loc = fn.getLoc();
  for (unsigned i = 0; i < 4; ++i)
    origins.access[i] =
        full.access[i]->getAttrOfType<DictionaryAttr>("contract.access");
  auto compute = full.dot->getAttr("contract.compute");
  auto provenance = full.dot->getAttr("contract.provenance");
  auto task = full.dot->getAttrOfType<DictionaryAttr>("contract.task");

  auto inputs = gridTypes(b, spec);
  fn.getBody().getBlocks().clear();
  fn.setFunctionType(b.getFunctionType(inputs, {}));
  fn.removeArgAttrsAttr();
  fn->setAttr("aref.source_grid", fn->removeAttr("contract.grid"));
  fn->removeAttr("contract.compute_graph");
  b.setInsertionPointToStart(fn.addEntryBlock());
  auto dot = linalg::MatmulOp::create(
      b, loc, ValueRange{fn.getArgument(0), fn.getArgument(1)},
      ValueRange{fn.getArgument(2)});
  dot->setAttr("contract.compute", compute);
  if (provenance)
    dot->setAttr("contract.provenance", provenance);
  if (task && task.get("origin_id"))
    dot->setAttr("contract.task", b.getDictionaryAttr({b.getNamedAttr(
                                      "origin_id", task.get("origin_id"))}));
  func::ReturnOp::create(b, loc);
}

// Ranked entries with unit launch dimensions already denote the whole
// matrix. They do not require a program ABI or a wrapper.
bool isUnitLaunch(func::FuncOp fn) {
  auto grid = fn->getAttrOfType<DenseI32ArrayAttr>("contract.grid");
  return grid && grid.asArrayRef() == ArrayRef<int32_t>{1, 1, 1} &&
         llvm::all_of(fn.getArgumentTypes(),
                      [](Type t) { return isa<MemRefType>(t); });
}

struct GridHostPass : PassWrapper<GridHostPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(GridHostPass)
  StringRef getArgument() const final { return "aref-wrap-grid-host"; }
  StringRef getDescription() const final {
    return "Execute the original verified Contract grid under host program "
           "loops";
  }
  void getDependentDialects(DialectRegistry &r) const final {
    r.insert<arith::ArithDialect, func::FuncDialect, memref::MemRefDialect,
             scf::SCFDialect>();
  }
  void runOnOperation() final {
    ModuleOp module = getOperation();
    auto entries = module.getOps<func::FuncOp>();
    if (!llvm::hasSingleElement(entries)) {
      module.emitError("expected one GEMM entry for the host grid launch");
      return signalPassFailure();
    }
    auto fn = *entries.begin();
    fn->removeAttr("aref.host_grid");
    if (!fn->hasAttr("contract.grid") || isUnitLaunch(fn))
      return;
    if (failed(contract::verifyKernelContract(module)))
      return signalPassFailure();
    Grid grid(fn);
    if (failed(grid.analyze()))
      return signalPassFailure();
    wrapGridForHost(fn, grid.spec);
    fn->setAttr("aref.host_grid", UnitAttr::get(fn.getContext()));
    for (NamedAttribute attr : module->getDiscardableAttrDictionary())
      if (attr.getName().strref().starts_with("contract."))
        module->removeAttr(attr.getName());
  }
};
} // namespace

SmallVector<Type> gridTypes(OpBuilder &b, const GemmSpec &spec) {
  auto rhs = MemRefType::get({spec.k, spec.n}, b.getI8Type());
  if (spec.nk)
    rhs =
        MemRefType::get({spec.k, spec.n}, b.getI8Type(),
                        StridedLayoutAttr::get(b.getContext(), 0, {1, spec.k}));
  return {MemRefType::get({spec.m, spec.k}, b.getI8Type()), rhs,
          MemRefType::get({spec.m, spec.n}, b.getI32Type())};
}

LogicalResult normalizeGrid(func::FuncOp fn, GridOrigins &origins) {
  if (isUnitLaunch(fn))
    return success();
  Grid grid(fn);
  if (failed(grid.analyze()))
    return failure();
  grid.rewrite(origins);
  return success();
}

void registerARefGridHostPass() { PassRegistration<GridHostPass>(); }
} // namespace buddy::aref
