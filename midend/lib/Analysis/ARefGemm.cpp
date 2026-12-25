//===- ARefGemm.cpp - Tile and recognize signed INT8 GEMM ---------------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "Analysis/ARefGemm.h"
#include "ARef/ARef.h"
#include "ARefGemmInternal.h"
#include "Analysis/KernelContract.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace buddy::aref {
namespace {

bool zeroI32(Value value) {
  return value.getType().isSignlessInteger(32) && matchPattern(value, m_Zero());
}

// Contract attributes can impose stricter semantics than the bare Linalg
// payload. Check before tiling (which replaces the original dot) and again
// when reconstructing a program from hand-written ARef.
LogicalResult checkSemantics(func::FuncOp fn) {
  auto result = fn.walk([](Operation *op) -> WalkResult {
    auto reject = [&](StringRef message) {
      op->emitError(message);
      return WalkResult::interrupt();
    };
    if (auto attr = op->getAttr("contract.compute")) {
      auto compute = dyn_cast<DictionaryAttr>(attr);
      if (!compute)
        return reject("expected a contract.compute dictionary");
      if (compute.get("order"))
        return reject(
            "reference-ordered matmul requires synchronous scalar execution");
      if (isa<linalg::MatmulOp>(op)) {
        Builder b(op->getContext());
        if (compute.get("kind") != b.getStringAttr("dot") ||
            (compute.get("signed") &&
             compute.get("signed") != b.getBoolAttr(true)) ||
            (compute.get("lhs") &&
             compute.get("lhs") != b.getStringAttr("i8")) ||
            (compute.get("rhs") &&
             compute.get("rhs") != b.getStringAttr("i8")) ||
            (compute.get("acc") &&
             compute.get("acc") != b.getStringAttr("i32")))
          return reject("contract.compute disagrees with signed INT8 GEMM");
      }
    }
    if (auto attr = op->getAttr("contract.access")) {
      auto access = dyn_cast<DictionaryAttr>(attr);
      auto mask =
          access ? access.getAs<DictionaryAttr>("mask") : DictionaryAttr();
      if (!mask ||
          mask.get("kind") != StringAttr::get(op->getContext(), "none") ||
          (mask.get("dynamic") &&
           mask.get("dynamic") != BoolAttr::get(op->getContext(), false)))
        return reject(
            "GEMM requires unmasked accesses with explicit static tail slices");
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

} // namespace

bool zeroFill(linalg::FillOp fill, Value acc) {
  if (fill.getNumResults() || fill.getInputs().size() != 1 ||
      fill.getOutputs().size() != 1 || fill.getOutputs()[0] != acc ||
      !matchPattern(fill.getInputs()[0], m_Zero()) ||
      !isa<IntegerType>(fill.getInputs()[0].getType()) ||
      !llvm::hasSingleElement(fill.getRegion()))
    return false;
  Block &body = fill.getRegion().front();
  if (body.getNumArguments() != 2 || !llvm::hasSingleElement(body))
    return false;
  auto yield = dyn_cast<linalg::YieldOp>(body.front());
  return yield && yield->getNumOperands() == 1 &&
         yield->getOperand(0) == body.getArgument(0);
}

// Match the region as well as the named op. A generic-form matmul can
// contain an arbitrary payload, including unsigned extensions or saturation.
bool signedDot(linalg::MatmulOp dot) {
  if (dot.getNumResults() || dot.getInputs().size() != 2 ||
      dot.getOutputs().size() != 1 ||
      dot.getCast() != linalg::TypeFn::cast_signed ||
      !llvm::hasSingleElement(dot.getRegion()))
    return false;
  Block &body = dot.getRegion().front();
  if (body.getNumArguments() != 3 ||
      std::distance(body.begin(), body.end()) != 5)
    return false;
  auto yield = dyn_cast<linalg::YieldOp>(body.back());
  if (!yield || yield->getNumOperands() != 1)
    return false;
  auto add = yield->getOperand(0).getDefiningOp<arith::AddIOp>();
  if (!add || add.getLhs() != body.getArgument(2) ||
      add.getOverflowFlags() != arith::IntegerOverflowFlags::none)
    return false;
  auto mul = add.getRhs().getDefiningOp<arith::MulIOp>();
  if (!mul || mul.getOverflowFlags() != arith::IntegerOverflowFlags::none)
    return false;
  auto a = mul.getLhs().getDefiningOp<arith::ExtSIOp>();
  auto b = mul.getRhs().getDefiningOp<arith::ExtSIOp>();
  return a && b && a.getIn() == body.getArgument(0) &&
         b.getIn() == body.getArgument(1) &&
         a.getIn().getType().isSignlessInteger(8) &&
         b.getIn().getType().isSignlessInteger(8) &&
         add.getType().isSignlessInteger(32);
}

namespace {} // namespace

bool signedRelu(linalg::GenericOp op, Value acc) {
  if (!op || op.getNumResults() || op.getOutputs().size() != 1 ||
      (acc && op.getOutputs()[0] != acc) || op.getInputs().size() > 1 ||
      (acc && !op.getInputs().empty() &&
       op.getInputs()[0] != op.getOutputs()[0]) ||
      !llvm::hasSingleElement(op.getRegion()) || op.getNumLoops() != 2 ||
      op.getNumParallelLoops() != 2 ||
      !llvm::all_of(op.getIndexingMapsArray(),
                    [](AffineMap map) { return map.isIdentity(); }))
    return false;
  Block &body = op.getRegion().front();
  if (body.empty() || body.getNumArguments() != op.getNumOperands())
    return false;
  auto yield = dyn_cast<linalg::YieldOp>(body.back());
  if (!yield || yield->getNumOperands() != 1)
    return false;
  auto max = yield->getOperand(0).getDefiningOp<arith::MaxSIOp>();
  if (!max || max->getBlock() != &body ||
      !llvm::all_of(body.without_terminator(), [&](Operation &item) {
        return &item == max || isa<arith::ConstantOp>(item);
      }))
    return false;
  // When `ins` is provided (out-of-place `@rvv` epilogue or explicit in-place
  // `ins`), the clamped value must come from the input argument `arg0`.
  if (!op.getInputs().empty())
    return (max.getLhs() == body.getArgument(0) && zeroI32(max.getRhs())) ||
           (max.getRhs() == body.getArgument(0) && zeroI32(max.getLhs()));
  return (llvm::is_contained(body.getArguments(), max.getLhs()) &&
          zeroI32(max.getRhs())) ||
         (llvm::is_contained(body.getArguments(), max.getRhs()) &&
          zeroI32(max.getLhs()));
}

namespace {

bool isRelu(linalg::GenericOp op, Value acc) { return signedRelu(op, acc); }

bool isMatrix(Value value, int64_t rows, int64_t cols, unsigned bits) {
  auto type = dyn_cast<MemRefType>(value.getType());
  return type && type.getShape() == ArrayRef<int64_t>({rows, cols}) &&
         type.getElementType().isSignlessInteger(bits) &&
         !type.getMemorySpace();
}

bool rowMajor(Value v) {
  auto type = cast<MemRefType>(v.getType());
  if (type.getLayout().isIdentity())
    return true;
  SmallVector<int64_t> strides;
  int64_t offset;
  return succeeded(type.getStridesAndOffset(strides, offset)) && !offset &&
         strides == SmallVector<int64_t>{type.getDimSize(1), 1};
}

FailureOr<GemmSpec> entryShape(func::FuncOp fn, bool transposeB) {
  if (fn.isExternal() || !llvm::hasSingleElement(fn.getBody()) ||
      fn.getNumResults() ||
      (fn.getNumArguments() != 3 && fn.getNumArguments() != 4))
    return fn.emitError(
        "expected one static GEMM entry (A, B, C/D) or (A, B, C, D)");
  for (Value arg : fn.getArguments()) {
    auto type = dyn_cast<MemRefType>(arg.getType());
    if (!type || type.getRank() != 2 || !type.hasStaticShape())
      return fn.emitError("GEMM requires static rank-two memref arguments");
    int64_t elements;
    if (llvm::MulOverflow(type.getDimSize(0), type.getDimSize(1), elements) ||
        elements > INT64_MAX / 4)
      return fn.emitError("GEMM buffer size overflows a signed byte offset");
  }
  Value a = fn.getArgument(0), b = fn.getArgument(1);
  auto aType = cast<MemRefType>(a.getType());
  auto bType = cast<MemRefType>(b.getType());
  int64_t m = aType.getDimSize(0), k = aType.getDimSize(1);
  int64_t n = bType.getDimSize(transposeB ? 0 : 1);
  if (!isMatrix(a, m, k, 8) || !rowMajor(a) ||
      !isMatrix(b, transposeB ? n : k, transposeB ? k : n, 8))
    return fn.emitError(
        "expected row-major A[M,K] and signed i8 B[K,N] or transposed B[N,K]");
  bool nk = transposeB;
  if (!rowMajor(b)) {
    SmallVector<int64_t> strides;
    int64_t offset;
    if (transposeB || failed(bType.getStridesAndOffset(strides, offset)) ||
        offset || strides != SmallVector<int64_t>{1, k})
      return fn.emitError("B must be contiguous in N or K with zero offset");
    nk = true;
  }
  for (Value arg : fn.getArguments().drop_front(2))
    if (!isMatrix(arg, m, n, 32) || !rowMajor(arg))
      return fn.emitError("C/D must be contiguous M x N i32 buffers");
  return GemmSpec{m, n, k, nk, false, fn.getNumArguments() == 3, false};
}

Value alloc(OpBuilder &b, Location loc, int64_t rows, int64_t cols, Type type) {
  return memref::AllocOp::create(b, loc, MemRefType::get({rows, cols}, type),
                                 b.getI64IntegerAttr(64));
}

void transferTile(OpBuilder &b, Location loc, Value src, Value dst,
                  DictionaryAttr access) {
  auto copy = memref::CopyOp::create(b, loc, src, dst);
  if (access)
    copy->setAttr("contract.access", access);
}

// Panelize the reduction only. Keeping the full logical M,N accumulator
// here lets the hardware planner choose the output tile shape independently.
// A final *static* panel handles nonmultiples without dynamic Contract masks.
void emitPanel(OpBuilder &b, linalg::MatmulOp original, Value a, Value rhs,
               Value acc, const GemmSpec &s, const GridOrigins &origins,
               OpFoldResult offset, int64_t length) {
  Location loc = original.getLoc();
  auto index = [&](int64_t i) { return b.getIndexAttr(i); };
  if (length != s.k) {
    a = memref::SubViewOp::create(b, loc, a, {index(0), offset},
                                  {index(s.m), index(length)},
                                  {index(1), index(1)});
    rhs = memref::SubViewOp::create(b, loc, rhs, {offset, index(0)},
                                    {index(length), index(s.n)},
                                    {index(1), index(1)});
  }
  Value lhsTile = alloc(b, loc, s.m, length, b.getI8Type());
  Value rhsTile = alloc(b, loc, length, s.n, b.getI8Type());
  transferTile(b, loc, a, lhsTile, origins.access[0]);
  transferTile(b, loc, rhs, rhsTile, origins.access[1]);
  auto dot = linalg::MatmulOp::create(b, loc, ValueRange{lhsTile, rhsTile},
                                      ValueRange{acc});
  // Split dots have the same source origin, but new SSA versions and task
  // IDs. Rebuild those fields from actual loads during Contract annotation.
  for (StringRef name : {"contract.compute", "contract.provenance"})
    if (auto attr = original->getAttr(name))
      dot->setAttr(name, attr);
  if (auto task = original->getAttrOfType<DictionaryAttr>("contract.task"))
    if (auto origin = task.get("origin_id"))
      dot->setAttr("contract.task",
                   b.getDictionaryAttr({b.getNamedAttr("origin_id", origin)}));
  memref::DeallocOp::create(b, loc, lhsTile);
  memref::DeallocOp::create(b, loc, rhsTile);
}

LogicalResult tile(func::FuncOp fn, int64_t panel, const GridOrigins &origins,
                   bool &changed) {
  if (fn.isExternal() || !llvm::hasSingleElement(fn.getBody()))
    return fn.emitError("expected one GEMM block");
  // Pre-tiled Contract inputs are validated against exact subviews, loop
  // bounds and accumulator dependencies by analyzeGemm below.
  if (!fn.getOps<scf::ForOp>().empty() ||
      !fn.getOps<memref::AllocOp>().empty() ||
      !fn.getOps<memref::AllocaOp>().empty() || fn->hasAttr("aref.empty_zero"))
    return success();
  if (failed(checkSemantics(fn)))
    return failure();
  if (!SymbolTable::symbolKnownUseEmpty(fn, fn->getParentOfType<ModuleOp>()))
    return fn.emitError(
        "automatic GEMM tiling requires an entry without internal callers");
  SmallVector<Operation *> ops;
  memref::TransposeOp view;
  for (Operation &op : fn.front()) {
    if (auto t = dyn_cast<memref::TransposeOp>(op)) {
      if (view || fn.getNumArguments() < 2 || t.getIn() != fn.getArgument(1) ||
          t.getPermutation() != AffineMap::getPermutationMap(
                                    ArrayRef<unsigned>{1, 0}, fn.getContext()))
        return t.emitError("expected one transpose of physical B[N,K]");
      view = t;
      continue;
    }
    if (!isa<arith::ConstantOp, func::ReturnOp>(op))
      ops.push_back(&op);
  }
  if (ops.empty() || ops.size() > 3)
    return fn.emitError("expected optional initialization, linalg.matmul and "
                        "optional signed ReLU");
  Operation *init = nullptr;
  if (isa<linalg::FillOp, memref::CopyOp>(ops.front()))
    init = ops.front();
  unsigned pos = init != nullptr;
  auto dot = pos < ops.size() ? dyn_cast<linalg::MatmulOp>(ops[pos])
                              : linalg::MatmulOp();
  if (!dot || !signedDot(dot))
    return fn.emitError(
        "expected signed i8 x i8 -> i32 linalg.matmul with wrapping addition");
  bool transpose = dot.hasUserDefinedMaps();
  if (transpose) {
    auto maps = linalg::MatmulOp::getDefaultIndexingMaps(fn.getContext());
    maps[1] = AffineMap::get(3, 0,
                             {getAffineDimExpr(1, fn.getContext()),
                              getAffineDimExpr(2, fn.getContext())},
                             fn.getContext());
    if (view || dot.getIndexingMapsArray() != maps)
      return dot.emitError(
          "only the default and transpose-B indexing maps are supported");
  }
  auto spec = entryShape(fn, transpose || view);
  if (failed(spec))
    return failure();
  Value lhs = fn.getArgument(0), rhs = fn.getArgument(1),
        out = fn.getArguments().back();
  if (view)
    rhs = view;
  if (dot.getInputs()[0] != lhs || dot.getInputs()[1] != rhs ||
      dot.getOutputs()[0] != out)
    return dot.emitError(
        "expected A and B as the first inputs and D as the last argument");
  auto fill = dyn_cast_or_null<linalg::FillOp>(init);
  auto copy = dyn_cast_or_null<memref::CopyOp>(init);
  if (bool(copy) != (fn.getNumArguments() == 4) ||
      (copy &&
       (copy.getSource() != fn.getArgument(2) || copy.getTarget() != out)) ||
      (fill && !zeroFill(fill, out)))
    return fn.emitError(
        "initialize with i32 zero or copy C into the separate output D");
  auto relu = pos + 1 < ops.size() ? dyn_cast<linalg::GenericOp>(ops[pos + 1])
                                   : linalg::GenericOp();
  if (ops.size() > pos + 2 || (ops.size() > pos + 1 && !isRelu(relu, out)))
    return fn.emitError(
        "unsupported GEMM epilogue, expected elementwise maxsi with zero");

  changed = true;
  OpBuilder b(dot);
  Location loc = dot.getLoc();
  if (transpose)
    rhs = memref::TransposeOp::create(
        b, loc, rhs,
        AffineMapAttr::get(AffineMap::getPermutationMap(
            ArrayRef<unsigned>{1, 0}, fn.getContext())));
  // Contract v1 deliberately requires positive local allocation sizes.
  // An empty output has no effects. Retain its ABI and optional epilogue
  // only for reporting; neither attribute can enable any memory accesses.
  if (!spec->m || !spec->n) {
    fn->setAttr("aref.empty_zero", b.getBoolAttr(bool(fill)));
    fn->setAttr("aref.empty_relu", b.getBoolAttr(bool(relu)));
    if (relu)
      relu.erase();
    dot.erase();
    if (init)
      init->erase();
    return success();
  }
  Value acc = alloc(b, loc, spec->m, spec->n, b.getI32Type());
  if (fill)
    linalg::FillOp::create(b, loc, fill.getInputs(), ValueRange{acc});
  else
    transferTile(b, loc, fn.getArgument(2), acc, origins.access[2]);
  if (spec->k > panel) {
    int64_t end = spec->k / panel * panel;
    Value lb = arith::ConstantIndexOp::create(b, loc, 0);
    Value ub = arith::ConstantIndexOp::create(b, loc, end);
    Value step = arith::ConstantIndexOp::create(b, loc, panel);
    auto loop = scf::ForOp::create(b, loc, lb, ub, step);
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(loop.getBody());
      emitPanel(b, dot, lhs, rhs, acc, *spec, origins, loop.getInductionVar(),
                panel);
    }
    if (end != spec->k)
      emitPanel(b, dot, lhs, rhs, acc, *spec, origins, b.getIndexAttr(end),
                spec->k - end);
  } else if (spec->k) {
    emitPanel(b, dot, lhs, rhs, acc, *spec, origins, b.getIndexAttr(0),
              spec->k);
  }
  if (relu) {
    for (OpOperand &operand : relu->getOpOperands())
      if (operand.get() == out)
        operand.set(acc);
    b.setInsertionPointAfter(relu);
  }
  transferTile(b, loc, acc, out, origins.access[3]);
  memref::DeallocOp::create(b, loc, acc);
  dot.erase();
  if (init)
    init->erase();
  return success();
}

struct TilePass : PassWrapper<TilePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TilePass)
  TilePass() = default;
  TilePass(const TilePass &other) : PassWrapper(other) {}
  Option<int64_t> panel{*this, "panel-k", llvm::cl::init(256),
                        llvm::cl::desc("Logical K reduction panel size")};
  StringRef getArgument() const final { return "aref-tile-gemm"; }
  StringRef getDescription() const final {
    return "Stage static signed GEMM as private K panels for Kernel Contract "
           "v1";
  }
  void getDependentDialects(DialectRegistry &r) const final {
    r.insert<arith::ArithDialect, linalg::LinalgDialect, memref::MemRefDialect,
             scf::SCFDialect>();
  }
  void runOnOperation() final {
    if (failed(prepareGemmTiles(getOperation(), panel)))
      return signalPassFailure();
  }
};
} // namespace

static LogicalResult checkLocalLifetime(Operation *free, Value local) {
  Block &block = *free->getBlock();
  if (!local.getDefiningOp<memref::AllocOp>() ||
      local.getDefiningOp()->getBlock() != &block)
    return free->emitError("GEMM can deallocate only a local allocation");
  SmallVector<Value> aliases{local};
  while (!aliases.empty()) {
    Value value = aliases.pop_back_val();
    for (Operation *user : value.getUsers()) {
      if (user == free)
        continue;
      Operation *scope = block.findAncestorOpInBlock(*user);
      if (!scope || !scope->isBeforeInBlock(free))
        return free->emitError(
            "GEMM local buffer is still live at deallocation");
      if (isa<memref::SubViewOp, memref::ReinterpretCastOp,
              memref::TransposeOp>(user))
        aliases.push_back(user->getResult(0));
    }
  }
  return success();
}

LogicalResult checkDeallocation(memref::DeallocOp free) {
  return checkLocalLifetime(free, free.getMemref());
}

LogicalResult checkIndexArithmetic(Operation *op) {
  if (auto divide = dyn_cast<arith::DivUIOp>(op)) {
    if (!divide.getType().isIndex() || divide.getIsExact() ||
        getConstantIntValue(divide.getRhs()).value_or(0) <= 0)
      return op->emitError(
          "expected index division by a positive constant without exact");
  } else if (auto sub = dyn_cast<arith::SubIOp>(op)) {
    if (!sub.getType().isIndex() ||
        sub.getOverflowFlags() != arith::IntegerOverflowFlags::none)
      return op->emitError("expected index subtraction without overflow flags");
  }
  return success();
}

namespace {
// A flat list of memory tasks in one execution scope. All side effects
// have to be accounted for, even if a task has no Contract annotation.
LogicalResult actions(Block &block, SmallVectorImpl<Operation *> &ops) {
  for (Operation &op : block) {
    if (isa<memref::CopyOp, scf::ForOp, linalg::LinalgOp>(op)) {
      ops.push_back(&op);
    } else if (auto free = dyn_cast<memref::DeallocOp>(op)) {
      if (failed(checkDeallocation(free)))
        return failure();
    } else if (isa<arith::DivUIOp, arith::SubIOp>(op)) {
      if (failed(checkIndexArithmetic(&op)))
        return failure();
    } else if (!isa<arith::ConstantOp, memref::AllocOp, memref::AllocaOp,
                    memref::TransposeOp, memref::SubViewOp,
                    memref::ReinterpretCastOp, func::ReturnOp, scf::YieldOp>(
                   op)) {
      return op.emitError("unexpected operation in static GEMM");
    }
  }
  return success();
}

bool transfer(Operation *op) { return isa<memref::CopyOp>(op); }

std::optional<int64_t> elements(MemRefType type) {
  if (!type || !type.hasStaticShape())
    return std::nullopt;
  int64_t count = 1;
  for (int64_t dim : type.getShape())
    if (llvm::MulOverflow(count, dim, count))
      return std::nullopt;
  return count;
}

} // namespace

// Permit a dense private backing allocation reinterpreted with K contiguous
// (e.g. a frontend's flattened B tile), but never a shifted or partial view.
Value privateRoot(Value v) {
  if (auto cast = v.getDefiningOp<memref::ReinterpretCastOp>()) {
    MemRefType ty = cast.getType();
    if (!ty.hasStaticShape() || ty.getRank() != 2 ||
        getConstantIntValue(cast.getMixedOffsets()[0]) != 0 ||
        !cast.getOffsets().empty() || !cast.getSizes().empty() ||
        !cast.getStrides().empty())
      return {};
    auto backing = dyn_cast<MemRefType>(cast.getSource().getType());
    auto size = elements(ty);
    SmallVector<int64_t> strides;
    int64_t offset;
    if (!size || !backing || !backing.getLayout().isIdentity() ||
        elements(backing) != size || cast.getStaticSizes() != ty.getShape() ||
        failed(ty.getStridesAndOffset(strides, offset)) || offset ||
        cast.getStaticStrides() != ArrayRef<int64_t>(strides) ||
        (!rowMajor(v) &&
         cast.getStaticStrides() != ArrayRef<int64_t>{1, ty.getDimSize(0)}))
      return {};
    v = cast.getSource();
  }
  auto type = dyn_cast<MemRefType>(v.getType());
  if (!elements(type) || !type.getLayout().isIdentity() ||
      !isa_and_nonnull<memref::AllocOp, memref::AllocaOp>(v.getDefiningOp()))
    return {};
  return v;
}

namespace {

// Check an entire [0,M) or [0,N) slice and the exact K offset. In a
// uniform loop the latter must be the IV itself, not a content version ID.
bool slice(Value v, Value input, unsigned kDim, int64_t begin, Value iv,
           int64_t rows, int64_t cols) {
  if (!isMatrix(v, rows, cols, 8))
    return false;
  auto sub = v.getDefiningOp<memref::SubViewOp>();
  if (!sub)
    return !iv && !begin && v == input;
  if (sub.getSource() != input ||
      sub.getStaticStrides() != ArrayRef<int64_t>{1, 1} ||
      sub.getStaticSizes() != ArrayRef<int64_t>{rows, cols})
    return false;
  auto offsets = sub.getMixedOffsets();
  if (getConstantIntValue(offsets[1 - kDim]) != 0)
    return false;
  return iv ? dyn_cast<Value>(offsets[kDim]) == iv
            : getConstantIntValue(offsets[kDim]) == begin;
}

LogicalResult checkPanel(ArrayRef<Operation *> ops, const GemmSpec &s, Value a,
                         Value b, Value acc, int64_t &cursor,
                         DenseSet<Value> &buffers, scf::ForOp loop = {}) {
  if (ops.size() != 3 || !transfer(ops[0]) || !transfer(ops[1]) ||
      !isa<linalg::MatmulOp>(ops[2]))
    return ops.front()->emitError(
        "expected two panel loads followed by linalg.matmul");
  auto dot = cast<linalg::MatmulOp>(ops[2]);
  if (!signedDot(dot) || dot.hasUserDefinedMaps() ||
      dot.getOutputs().front() != acc)
    return dot.emitError(
        "expected a signed i8 x i8 -> i32 GEMM using one accumulator");
  Value lhs = dot.getInputs()[0], rhs = dot.getInputs()[1];
  auto type = dyn_cast<MemRefType>(lhs.getType());
  if (!type || type.getRank() != 2 || !type.hasStaticShape())
    return dot.emitError("expected a static two-dimensional A tile");
  int64_t width = type.getDimSize(1);
  Value ra = privateRoot(lhs), rb = privateRoot(rhs);
  if (!ra || !rb || ra == rb || ra == privateRoot(acc) ||
      rb == privateRoot(acc) || !isMatrix(lhs, s.m, width, 8) ||
      !isMatrix(rhs, width, s.n, 8) || (s.k && !width) || width > s.k - cursor)
    return dot.emitError(
        "expected private, non-overlapping GEMM tiles of consistent size");
  buffers.insert(ra);
  buffers.insert(rb);
  Value iv;
  int64_t end = cursor + width;
  if (loop) {
    if (!loop.getInductionVar().getType().isIndex())
      return loop.emitError("K loop requires an index induction variable");
    auto lb = getConstantIntValue(loop.getLowerBound());
    auto ub = getConstantIntValue(loop.getUpperBound());
    auto step = getConstantIntValue(loop.getStep());
    if (!lb || !ub || !step || *lb != cursor || *ub <= cursor || *ub > s.k ||
        *step != width || !width || (*ub - cursor) % width ||
        loop.getNumResults() > 1 ||
        (loop.getNumResults() && !isa<TokenType>(loop.getResult(0).getType())))
      return loop.emitError("K loop needs contiguous static coverage with step "
                            "equal to panel width");
    iv = loop.getInductionVar();
    end = *ub;
  }
  Operation *aCopy = ops[0], *bCopy = ops[1];
  if (aCopy->getOperand(1) != lhs)
    std::swap(aCopy, bCopy);
  if (aCopy->getOperand(1) != lhs || bCopy->getOperand(1) != rhs ||
      !slice(aCopy->getOperand(0), a, 1, cursor, iv, s.m, width) ||
      !slice(bCopy->getOperand(0), b, 0, cursor, iv, width, s.n))
    return dot.emitError(
        "GEMM panel copies must read the matching contiguous A and B K slices");
  cursor = end;
  return success();
}

} // namespace

LogicalResult prepareGemmTiles(ModuleOp module, int64_t panel) {
  if (panel <= 0)
    return module.emitError("panel-k must be positive");
  bool contractInput = module->hasAttr("contract.version");
  if (contractInput && failed(contract::verifyKernelContract(module)))
    return failure();
  bool changed = false;
  for (auto fn : module.getOps<func::FuncOp>()) {
    if (fn.isExternal())
      continue;
    GridOrigins origins{};
    if (fn->hasAttr("contract.grid")) {
      if (!contractInput)
        return fn.emitError(
            "whole-grid lowering requires a verified Kernel Contract");
      if (failed(normalizeGrid(fn, origins)))
        return failure();
    }
    if (failed(tile(fn, panel, origins, changed)) || failed(analyzeGemm(fn)))
      return failure();
  }
  // An existing tiled contract keeps its exact version graph and source
  // lineage. For a direct dot, only the new panel buffers and tasks need a
  // fresh graph. Do not silently replace the frontend's producer name.
  if (contractInput && changed) {
    auto producer = module->getAttrOfType<StringAttr>("contract.producer");
    if (failed(contract::annotateKernelContract(module, producer.getValue())) ||
        failed(contract::verifyKernelContract(module)))
      return failure();
  }
  return success();
}

FailureOr<GemmSpec> analyzeGemm(func::FuncOp fn) {
  if (fn.isExternal() || !llvm::hasSingleElement(fn.getBody()))
    return fn.emitError("expected a defined, single-block GEMM entry");
  if (failed(checkSemantics(fn)))
    return failure();
  memref::TransposeOp transpose;
  for (auto view : fn.getOps<memref::TransposeOp>()) {
    if (transpose || fn.getNumArguments() < 2 ||
        view.getIn() != fn.getArgument(1) ||
        view.getPermutation() != AffineMap::getPermutationMap(
                                     ArrayRef<unsigned>{1, 0}, fn.getContext()))
      return view.emitError("expected one transpose of physical B[N,K]");
    transpose = view;
  }
  auto spec = entryShape(fn, bool(transpose));
  if (failed(spec))
    return failure();
  SmallVector<Operation *> tasks;
  if (failed(actions(fn.front(), tasks)))
    return failure();
  DenseSet<Value> buffers;
  auto checkBuffers = [&]() -> LogicalResult {
    auto walk = fn.walk([&](Operation *op) {
      if (isa<memref::AllocOp, memref::AllocaOp>(op) &&
          !buffers.contains(op->getResult(0))) {
        op->emitError("unexpected allocation outside the GEMM buffers");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    return failure(walk.wasInterrupted());
  };
  if (!spec->m || !spec->n) {
    auto zero = fn->getAttrOfType<BoolAttr>("aref.empty_zero");
    auto relu = fn->getAttrOfType<BoolAttr>("aref.empty_relu");
    if (!tasks.empty() || !zero || !relu ||
        (zero.getValue() && fn.getNumArguments() != 3))
      return fn.emitError(
          "expected a normalized empty GEMM with no memory effects");
    spec->zero = zero.getValue();
    spec->inplace &= !spec->zero;
    spec->relu = relu.getValue();
    if (failed(checkBuffers()))
      return failure();
    return spec;
  }
  if (tasks.size() < 2 || !transfer(tasks.back()) ||
      tasks.back()->getOperand(1) != fn.getArguments().back())
    return fn.emitError("GEMM must end with exactly one external result copy");
  Value acc = tasks.back()->getOperand(0);
  if (!privateRoot(acc) || !isMatrix(acc, spec->m, spec->n, 32))
    return fn.emitError("GEMM requires a private i32 accumulator");
  buffers.insert(privateRoot(acc));
  tasks.pop_back();
  if (auto relu = dyn_cast<linalg::GenericOp>(tasks.back())) {
    if (tasks.size() == 1 || !isRelu(relu, acc))
      return relu.emitError(
          "expected exactly one in-place signed ReLU after the final dot");
    spec->relu = true;
    tasks.pop_back();
  }
  Operation *init = tasks.front();
  if (auto fill = dyn_cast<linalg::FillOp>(init)) {
    if (!zeroFill(fill, acc) || fn.getNumArguments() != 3)
      return fill.emitError("expected a zero-filled private accumulator");
    spec->zero = true;
    spec->inplace = false;
  } else if (!transfer(init) || init->getOperand(0) != fn.getArgument(2) ||
             init->getOperand(1) != acc) {
    return init->emitError(
        "expected initialization of the GEMM accumulator from C");
  }
  Value a = fn.getArgument(0), b = fn.getArgument(1);
  if (transpose)
    b = transpose;
  ArrayRef<Operation *> rest = ArrayRef(tasks).drop_front();
  if (rest.empty() && spec->k)
    return fn.emitError("expected at least one GEMM panel");
  int64_t cursor = 0;
  while (!rest.empty()) {
    if (auto loop = dyn_cast<scf::ForOp>(rest.front())) {
      SmallVector<Operation *> body;
      if (failed(actions(*loop.getBody(), body)))
        return failure();
      if (body.empty())
        return loop.emitError("empty GEMM panel body");
      if (failed(checkPanel(body, *spec, a, b, acc, cursor, buffers, loop)))
        return failure();
      rest = rest.drop_front();
    } else {
      if (rest.size() < 3)
        return rest.front()->emitError("incomplete GEMM panel");
      if (failed(checkPanel(rest.take_front(3), *spec, a, b, acc, cursor,
                            buffers)))
        return failure();
      rest = rest.drop_front(3);
    }
  }
  if (cursor != spec->k)
    return fn.emitError("GEMM panels do not cover all of K");
  if (failed(checkBuffers()))
    return failure();
  return spec;
}

void registerARefGemmPasses() {
  PassRegistration<TilePass>();
  registerARefGridHostPass();
}
} // namespace buddy::aref
