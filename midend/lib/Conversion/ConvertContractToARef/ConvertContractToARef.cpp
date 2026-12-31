//===- ConvertContractToARef.cpp - Schedule Contract into Triton-style ARef
//===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "ARef/ARef.h"
#include "Analysis/ARefGemm.h"
#include "Analysis/ARefMachine.h"
#include "Analysis/ARefSimulator.h"
#include "Analysis/KernelContract.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include <algorithm>
#include <array>
#include <map>
#include <set>

using namespace mlir;

namespace buddy::aref {

void registerARefLoweringPasses();
void registerARefCombinePass();
void registerARefSoftwarePipelinePass();

namespace {

using Id = int64_t;

struct SchedulerConfig {
  std::string pipeline = "both";
  std::string order = "nm";
  int64_t tm = 32;
  int64_t tn = 32;
  int64_t panelK = 256;
  int64_t depth = 2;
  int64_t window = 4;
  bool reuse = true;
  bool autoPartition = false;
  Machine machine;

  int64_t effectiveWindow() const {
    return (pipeline == "serial" || pipeline == "intra") ? 1 : window;
  }
};

struct PanelSegment {
  bool isLoop = false;
  int64_t kBegin = 0;
  int64_t width = 0;
  int64_t count = 1;
};

struct ExtractedGemm {
  GemmSpec spec{};
  SmallVector<PanelSegment> segments;
  int64_t totalPanels = 0;
  int64_t maxPanelWidth = 1;
  bool sharedScratch = false;
};

Value rootAlloc(Value v) {
  while (auto view = v.getDefiningOp<ViewLikeOpInterface>())
    v = view.getViewSource();
  return v;
}

StringRef chooseAutoOrder(const GemmSpec &spec, const SchedulerConfig &cfg) {
  if (cfg.tm <= 0 || cfg.tn <= 0 || cfg.window <= 1 || !cfg.reuse ||
      cfg.pipeline == "serial" || cfg.pipeline == "intra")
    return "nm";
  auto saved = [&](int64_t size, int64_t step, int64_t other) {
    auto tiles = llvm::divideCeil(size, step);
    return (tiles - llvm::divideCeil(tiles, cfg.window)) *
           static_cast<double>(other);
  };
  return saved(spec.n, cfg.tn, spec.m) > saved(spec.m, cfg.tm, spec.n) ? "mn"
                                                                       : "nm";
}

LogicalResult extractSyncGemm(func::FuncOp fn, ExtractedGemm &out) {
  auto spec = analyzeGemm(fn);
  if (failed(spec))
    return failure();
  out.spec = *spec;
  if (!spec->m || !spec->n)
    return success();

  DenseSet<Value> seenScratch;
  int64_t cursor = 0;
  for (Operation &op : fn.front()) {
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      int64_t lb = *getConstantIntValue(loop.getLowerBound());
      int64_t ub = *getConstantIntValue(loop.getUpperBound());
      int64_t step = *getConstantIntValue(loop.getStep());
      int64_t cnt = (ub - lb) / step;
      out.segments.push_back({true, cursor, step, cnt});
      out.totalPanels += cnt;
      out.maxPanelWidth = std::max(out.maxPanelWidth, step);
      cursor = ub;
      for (Operation &inner : *loop.getBody()) {
        if (auto copy = dyn_cast<memref::CopyOp>(inner)) {
          Value dst = rootAlloc(copy.getTarget());
          if (dst.getParentBlock() != loop.getBody() ||
              !seenScratch.insert(dst).second)
            out.sharedScratch = true;
        }
      }
    } else if (auto dot = dyn_cast<linalg::MatmulOp>(op)) {
      auto aTy = cast<MemRefType>(dot.getInputs()[0].getType());
      int64_t w = aTy.getDimSize(1);
      out.segments.push_back({false, cursor, w, 1});
      out.totalPanels += 1;
      out.maxPanelWidth = std::max(out.maxPanelWidth, w);
      cursor += w;
    } else if (auto copy = dyn_cast<memref::CopyOp>(op)) {
      Value src = rootAlloc(copy.getSource());
      if (src == fn.getArgument(0) || src == fn.getArgument(1)) {
        Value dst = rootAlloc(copy.getTarget());
        if (!seenScratch.insert(dst).second)
          out.sharedScratch = true;
      }
    }
  }
  return success();
}

Value makeStaticSubview2D(OpBuilder &b, Location loc, Value base, int64_t off0,
                          int64_t off1, int64_t sz0, int64_t sz1) {
  auto mr = cast<MemRefType>(base.getType());
  if (off0 == 0 && off1 == 0 && mr.getDimSize(0) == sz0 &&
      mr.getDimSize(1) == sz1)
    return base;
  return memref::SubViewOp::create(
      b, loc, base,
      ArrayRef<OpFoldResult>{b.getIndexAttr(off0), b.getIndexAttr(off1)},
      ArrayRef<OpFoldResult>{b.getIndexAttr(sz0), b.getIndexAttr(sz1)},
      ArrayRef<OpFoldResult>{b.getIndexAttr(1), b.getIndexAttr(1)});
}

Value makeMixedSubview2D(OpBuilder &b, Location loc, Value base,
                         OpFoldResult off0, OpFoldResult off1, int64_t sz0,
                         int64_t sz1) {
  return memref::SubViewOp::create(
      b, loc, base, ArrayRef<OpFoldResult>{off0, off1},
      ArrayRef<OpFoldResult>{b.getIndexAttr(sz0), b.getIndexAttr(sz1)},
      ArrayRef<OpFoldResult>{b.getIndexAttr(1), b.getIndexAttr(1)});
}

Value createMultiBufferChannel(OpBuilder &b, Location loc, int64_t depth,
                               int64_t rows, int64_t cols, Type elemTy,
                               StringRef role) {
  auto bufTy = MemRefType::get({depth, rows, cols}, elemTy);
  Value alloc = memref::AllocOp::create(b, loc, bufTy, b.getI64IntegerAttr(64));
  auto create = CreateOp::create(b, loc, ValueRange{alloc});
  if (!role.empty())
    create->setAttr("aref.role", b.getStringAttr(role));
  return create.getRef();
}

linalg::MatmulOp emitSignedMatmul(OpBuilder &b, Location loc, Value lhs,
                                  Value rhs, Value acc) {
  auto dot =
      linalg::MatmulOp::create(b, loc, ValueRange{lhs, rhs}, ValueRange{acc});
  dot.setCast(linalg::TypeFn::cast_signed);
  Region &reg = dot.getRegion();
  reg.getBlocks().clear();
  OpBuilder::InsertionGuard g(b);
  Block *body = b.createBlock(&reg, reg.end(),
                              {b.getI8Type(), b.getI8Type(), b.getI32Type()},
                              {loc, loc, loc});
  b.setInsertionPointToStart(body);
  Value aExt =
      arith::ExtSIOp::create(b, loc, b.getI32Type(), body->getArgument(0));
  Value bExt =
      arith::ExtSIOp::create(b, loc, b.getI32Type(), body->getArgument(1));
  Value prod = arith::MulIOp::create(b, loc, aExt, bExt);
  Value sum = arith::AddIOp::create(b, loc, body->getArgument(2), prod);
  linalg::YieldOp::create(b, loc, sum);
  return dot;
}

linalg::FillOp emitZeroFill(OpBuilder &b, Location loc, Value zeroI32,
                            Value acc) {
  return linalg::FillOp::create(b, loc, ValueRange{zeroI32}, ValueRange{acc});
}

linalg::GenericOp emitSignedRelu(OpBuilder &b, Location loc, Value zeroI32,
                                 Value srcAcc, Value dstD) {
  AffineMap idMap = b.getMultiDimIdentityMap(2);
  SmallVector<AffineMap> maps{idMap, idMap};
  SmallVector<utils::IteratorType> iters{utils::IteratorType::parallel,
                                         utils::IteratorType::parallel};
  return linalg::GenericOp::create(
      b, loc, TypeRange{}, ValueRange{srcAcc}, ValueRange{dstD}, maps, iters,
      [&](OpBuilder &nb, Location nloc, ValueRange args) {
        Value clamped = arith::MaxSIOp::create(nb, nloc, args[0], zeroI32);
        linalg::YieldOp::create(nb, nloc, clamped);
      });
}

// Structured loop materializer for large tile grids or ultra-long K reductions,
// emitting pure Triton-style ARef channels without stage/generation arithmetic.
LogicalResult materializeStructuredLongKGemm(func::FuncOp fn,
                                             const ExtractedGemm &gemm,
                                             const SchedulerConfig &cfg) {
  const GemmSpec &spec = gemm.spec;
  MLIRContext *ctx = fn.getContext();
  OpBuilder b(ctx);
  Location loc = fn.getLoc();

  bool nm = cfg.order == "nm";
  int64_t effDepth = (cfg.pipeline == "serial" || cfg.pipeline == "inter" ||
                      gemm.sharedScratch)
                         ? 1
                         : cfg.depth;

  int64_t maxRows = std::min(cfg.tm, spec.m);
  int64_t maxCols = std::min(cfg.tn, spec.n);
  int64_t maxK = std::max<int64_t>(1, gemm.maxPanelWidth);

  Value argA = fn.getArgument(0);
  Value argB = fn.getArgument(1);
  Value argOut = fn.getArguments().back();
  Value argC = !spec.zero ? fn.getArgument(2) : Value();

  fn.front().clear();
  b.setInsertionPointToStart(&fn.front());
  Value logicalB = argB;
  auto bArgTy = cast<MemRefType>(argB.getType());
  if (spec.nk && bArgTy.getLayout().isIdentity()) {
    logicalB = memref::TransposeOp::create(
        b, loc, argB,
        AffineMapAttr::get(
            AffineMap::getPermutationMap(ArrayRef<unsigned>{1, 0}, ctx)));
  }

  auto prog = ProgramOp::create(b, loc, machineToAttr(ctx, cfg.machine));
  prog->setAttr("aref.pipeline", b.getStringAttr(cfg.pipeline));
  prog->setAttr("aref.order", b.getStringAttr(cfg.order));
  prog->setAttr("aref.tile_m", b.getI64IntegerAttr(cfg.tm));
  prog->setAttr("aref.tile_n", b.getI64IntegerAttr(cfg.tn));
  prog->setAttr("aref.depth", b.getI64IntegerAttr(cfg.depth));
  prog->setAttr("aref.window", b.getI64IntegerAttr(cfg.window));
  prog->setAttr("aref.reuse", b.getBoolAttr(cfg.reuse));
  func::ReturnOp::create(b, loc);

  Block *pBlock = b.createBlock(&prog.getBody());
  b.setInsertionPointToStart(pBlock);

  Value chA, chB, chC, chAcc, chD;
  if (!spec.zero)
    chC = createMultiBufferChannel(b, loc, 1, maxRows, maxCols, b.getI32Type(),
                                   "C");
  if (spec.k > 0) {
    chA = createMultiBufferChannel(b, loc, effDepth, maxRows, maxK,
                                   b.getI8Type(), "A");
    chB = createMultiBufferChannel(b, loc, effDepth, maxK, maxCols,
                                   b.getI8Type(), "B");
  }
  chAcc = createMultiBufferChannel(b, loc, 1, maxRows, maxCols, b.getI32Type(),
                                   "ACC");
  if (spec.relu)
    chD = createMultiBufferChannel(b, loc, 1, maxRows, maxCols, b.getI32Type(),
                                   "D");
  Value outCh = spec.relu ? chD : chAcc;

  auto createStream = [&](StringRef engine) {
    b.setInsertionPointToEnd(pBlock);
    auto stream = WithOp::create(b, loc, FlatSymbolRefAttr::get(ctx, engine),
                                 b.getI64IntegerAttr(0));
    return b.createBlock(&stream.getBody());
  };
  Block *loaderBlock = (spec.k || !spec.zero)
                           ? createStream(cfg.machine.defaultEngineFor("copy"))
                           : nullptr;
  Block *storeBlock = createStream("storer");
  Block *rvmBlock = createStream(cfg.machine.defaultEngineFor("matrix"));
  Block *rvvBlock = spec.relu
                        ? createStream(cfg.machine.defaultEngineFor("vector"))
                        : nullptr;

  auto constIdx = [&](OpBuilder &sb, int64_t v) -> Value {
    return arith::ConstantIndexOp::create(sb, loc, v);
  };

  struct AxisSegment {
    int64_t beginTile = 0;
    int64_t count = 0;
    int64_t extent = 0;
    bool isLoop = false;
  };
  SmallVector<AxisSegment, 2> mSegs, nSegs;
  if (spec.m / cfg.tm > 0)
    mSegs.push_back({0, spec.m / cfg.tm, cfg.tm, (spec.m / cfg.tm) > 1});
  if (spec.m % cfg.tm > 0)
    mSegs.push_back({spec.m / cfg.tm, 1, spec.m % cfg.tm, false});
  if (spec.n / cfg.tn > 0)
    nSegs.push_back({0, spec.n / cfg.tn, cfg.tn, (spec.n / cfg.tn) > 1});
  if (spec.n % cfg.tn > 0)
    nSegs.push_back({spec.n / cfg.tn, 1, spec.n % cfg.tn, false});

  const auto &outerSegs = nm ? nSegs : mSegs;
  const auto &innerSegs = nm ? mSegs : nSegs;

  int64_t tileBase = 0;
  int64_t window = cfg.effectiveWindow();
  for (const AxisSegment &oSeg : outerSegs) {
    for (const AxisSegment &iSeg : innerSegs) {
      const AxisSegment &mSeg = nm ? iSeg : oSeg;
      const AxisSegment &nSeg = nm ? oSeg : iSeg;
      int64_t rows = mSeg.extent;
      int64_t cols = nSeg.extent;

      auto emitInTileLoops = [&](Block *rootBlock, auto bodyBuilder) {
        if (!rootBlock)
          return;
        b.setInsertionPointToEnd(rootBlock);
        Value oIv;
        Block *afterOuter = rootBlock;
        if (oSeg.isLoop) {
          auto oLoop = scf::ForOp::create(
              b, loc, constIdx(b, 0), constIdx(b, oSeg.count), constIdx(b, 1));
          b.setInsertionPointToStart(oLoop.getBody());
          oIv = oLoop.getInductionVar();
          afterOuter = oLoop.getBody();
        } else {
          oIv = constIdx(b, 0);
        }

        Value iIv;
        Block *tileBodyBlock = afterOuter;
        if (iSeg.isLoop) {
          if (oSeg.isLoop)
            b.setInsertionPoint(afterOuter->getTerminator());
          auto iLoop = scf::ForOp::create(
              b, loc, constIdx(b, 0), constIdx(b, iSeg.count), constIdx(b, 1));
          b.setInsertionPointToStart(iLoop.getBody());
          iIv = iLoop.getInductionVar();
          tileBodyBlock = iLoop.getBody();
        } else {
          if (oSeg.isLoop)
            b.setInsertionPoint(afterOuter->getTerminator());
          iIv = constIdx(b, 0);
        }

        auto setBodyEnd = [&]() {
          if (tileBodyBlock->empty() ||
              !tileBodyBlock->back().hasTrait<OpTrait::IsTerminator>())
            b.setInsertionPointToEnd(tileBodyBlock);
          else
            b.setInsertionPoint(tileBodyBlock->getTerminator());
        };
        setBodyEnd();

        // The full quadrants and their fringes execute in separate nests.
        // Count stores in that traversal order, including prior quadrants.
        if ((rootBlock == loaderBlock || rootBlock == rvmBlock) &&
            tileBase + oSeg.count * iSeg.count > window) {
          Value row =
              arith::MulIOp::create(b, loc, oIv, constIdx(b, iSeg.count));
          Value tile = arith::AddIOp::create(b, loc, row, iIv);
          if (tileBase)
            tile = arith::AddIOp::create(b, loc, tile, constIdx(b, tileBase));
          Value limit = constIdx(b, window);
          Value wraps = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::uge,
                                              tile, limit);
          auto guard = scf::IfOp::create(b, loc, wraps, false);
          OpBuilder::InsertionGuard insertion(b);
          b.setInsertionPointToStart(guard.thenBlock());
          Value prior = arith::SubIOp::create(b, loc, tile, limit);
          WaitStoreOp::create(b, loc, outCh, prior, window);
        }

        Value mLocal = nm ? iIv : oIv;
        Value nLocal = nm ? oIv : iIv;
        Value mTile =
            arith::AddIOp::create(b, loc, constIdx(b, mSeg.beginTile), mLocal);
        Value nTile =
            arith::AddIOp::create(b, loc, constIdx(b, nSeg.beginTile), nLocal);
        Value r0Val = arith::MulIOp::create(b, loc, mTile, constIdx(b, cfg.tm));
        Value c0Val = arith::MulIOp::create(b, loc, nTile, constIdx(b, cfg.tn));

        bodyBuilder(setBodyEnd, r0Val, c0Val);
      };

      // Input transfers can advance independently of output readiness.
      emitInTileLoops(loaderBlock, [&](auto setBodyEnd, Value r0Val,
                                       Value c0Val) {
        if (!spec.zero) {
          auto enterC = PutEnterOp::create(b, loc, chC);
          Value srcC =
              makeMixedSubview2D(b, loc, argC, r0Val, c0Val, rows, cols);
          Value dstC = makeStaticSubview2D(b, loc, enterC.getBuffers()[0], 0, 0,
                                           rows, cols);
          memref::CopyOp::create(b, loc, srcC, dstC);
          PutExitOp::create(b, loc, chC, enterC.getToken(),
                            {AsyncOpKind::DMALoad});
        }

        for (const PanelSegment &seg : gemm.segments) {
          if (seg.isLoop && seg.count > 1) {
            Value lb = constIdx(b, 0);
            Value ub = constIdx(b, seg.count);
            Value stepOne = constIdx(b, 1);
            Value widthVal = constIdx(b, seg.width);
            Value kStartVal = constIdx(b, seg.kBegin);

            auto kLoop = scf::ForOp::create(b, loc, lb, ub, stepOne);
            b.setInsertionPointToStart(kLoop.getBody());
            Value pIv = kLoop.getInductionVar();
            Value kStep = arith::MulIOp::create(b, loc, pIv, widthVal);
            Value kOff = arith::AddIOp::create(b, loc, kStartVal, kStep);

            auto enterA = PutEnterOp::create(b, loc, chA);
            Value srcA =
                makeMixedSubview2D(b, loc, argA, r0Val, kOff, rows, seg.width);
            Value dstA = makeStaticSubview2D(b, loc, enterA.getBuffers()[0], 0,
                                             0, rows, seg.width);
            memref::CopyOp::create(b, loc, srcA, dstA);
            PutExitOp::create(b, loc, chA, enterA.getToken(),
                              {AsyncOpKind::DMALoad});

            auto enterB = PutEnterOp::create(b, loc, chB);
            Value srcB = makeMixedSubview2D(b, loc, logicalB, kOff, c0Val,
                                            seg.width, cols);
            Value dstB = makeStaticSubview2D(b, loc, enterB.getBuffers()[0], 0,
                                             0, seg.width, cols);
            memref::CopyOp::create(b, loc, srcB, dstB);
            PutExitOp::create(b, loc, chB, enterB.getToken(),
                              {AsyncOpKind::DMALoad});

            setBodyEnd();
          } else {
            for (int64_t j = 0; j < seg.count; ++j) {
              int64_t kOff = seg.kBegin + j * seg.width;
              auto enterA = PutEnterOp::create(b, loc, chA);
              Value srcA = makeMixedSubview2D(
                  b, loc, argA, r0Val, b.getIndexAttr(kOff), rows, seg.width);
              Value dstA = makeStaticSubview2D(b, loc, enterA.getBuffers()[0],
                                               0, 0, rows, seg.width);
              memref::CopyOp::create(b, loc, srcA, dstA);
              PutExitOp::create(b, loc, chA, enterA.getToken(),
                                {AsyncOpKind::DMALoad});

              auto enterB = PutEnterOp::create(b, loc, chB);
              Value srcB =
                  makeMixedSubview2D(b, loc, logicalB, b.getIndexAttr(kOff),
                                     c0Val, seg.width, cols);
              Value dstB = makeStaticSubview2D(b, loc, enterB.getBuffers()[0],
                                               0, 0, seg.width, cols);
              memref::CopyOp::create(b, loc, srcB, dstB);
              PutExitOp::create(b, loc, chB, enterB.getToken(),
                                {AsyncOpKind::DMALoad});
            }
          }
        }
      });

      emitInTileLoops(
          storeBlock, [&](auto /*setBodyEnd*/, Value r0Val, Value c0Val) {
            auto getOut = GetEnterOp::create(b, loc, outCh);
            Value srcOut = makeStaticSubview2D(b, loc, getOut.getBuffers()[0],
                                               0, 0, rows, cols);
            Value dstOut =
                makeMixedSubview2D(b, loc, argOut, r0Val, c0Val, rows, cols);
            memref::CopyOp::create(b, loc, srcOut, dstOut);
            GetExitOp::create(b, loc, outCh, getOut.getToken(),
                              {AsyncOpKind::DMAStore});
          });

      // RVM keeps ownership of ACC across the entire K reduction.
      emitInTileLoops(rvmBlock, [&](auto setBodyEnd, Value /*r0Val*/,
                                    Value /*c0Val*/) {
        auto putAcc = PutEnterOp::create(b, loc, chAcc);
        Value accTok = putAcc.getToken();
        Value accInit = makeStaticSubview2D(b, loc, putAcc.getBuffers()[0], 0,
                                            0, rows, cols);
        if (spec.zero) {
          Value z32 = arith::ConstantIntOp::create(b, loc, 0, 32);
          emitZeroFill(b, loc, z32, accInit);
        } else {
          auto getC = GetEnterOp::create(b, loc, chC);
          Value cView = makeStaticSubview2D(b, loc, getC.getBuffers()[0], 0, 0,
                                            rows, cols);
          memref::CopyOp::create(b, loc, cView, accInit);
          GetExitOp::create(b, loc, chC, getC.getToken(),
                            {AsyncOpKind::RVMMMA});
        }

        for (const PanelSegment &seg : gemm.segments) {
          if (seg.isLoop && seg.count > 1) {
            Value lb = constIdx(b, 0);
            Value ub = constIdx(b, seg.count);
            Value stepOne = constIdx(b, 1);
            auto kLoop =
                scf::ForOp::create(b, loc, lb, ub, stepOne, ValueRange{accTok});
            b.setInsertionPointToStart(kLoop.getBody());
            Value iterTok = kLoop.getRegionIterArg(0);

            auto ga = GetEnterOp::create(b, loc, chA);
            auto gb = GetEnterOp::create(b, loc, chB);
            auto accBuf = BufferOp::create(b, loc, chAcc, iterTok);
            Value va = makeStaticSubview2D(b, loc, ga.getBuffers()[0], 0, 0,
                                           rows, seg.width);
            Value vb = makeStaticSubview2D(b, loc, gb.getBuffers()[0], 0, 0,
                                           seg.width, cols);
            Value vc = makeStaticSubview2D(b, loc, accBuf.getBuffers()[0], 0, 0,
                                           rows, cols);
            emitSignedMatmul(b, loc, va, vb, vc);
            GetExitOp::create(b, loc, chA, ga.getToken(),
                              {AsyncOpKind::RVMMMA});
            GetExitOp::create(b, loc, chB, gb.getToken(),
                              {AsyncOpKind::RVMMMA});
            scf::YieldOp::create(b, loc, ValueRange{iterTok});
            setBodyEnd();
            accTok = kLoop.getResult(0);
          } else {
            for (int64_t j = 0; j < seg.count; ++j) {
              auto ga = GetEnterOp::create(b, loc, chA);
              auto gb = GetEnterOp::create(b, loc, chB);
              auto accBuf = BufferOp::create(b, loc, chAcc, accTok);
              Value va = makeStaticSubview2D(b, loc, ga.getBuffers()[0], 0, 0,
                                             rows, seg.width);
              Value vb = makeStaticSubview2D(b, loc, gb.getBuffers()[0], 0, 0,
                                             seg.width, cols);
              Value vc = makeStaticSubview2D(b, loc, accBuf.getBuffers()[0], 0,
                                             0, rows, cols);
              emitSignedMatmul(b, loc, va, vb, vc);
              GetExitOp::create(b, loc, chA, ga.getToken(),
                                {AsyncOpKind::RVMMMA});
              GetExitOp::create(b, loc, chB, gb.getToken(),
                                {AsyncOpKind::RVMMMA});
            }
          }
        }
        PutExitOp::create(b, loc, chAcc, accTok, {AsyncOpKind::RVMMMA});
      });

      // Optional RVV epilogue stream.
      if (spec.relu) {
        emitInTileLoops(rvvBlock, [&](auto /*setBodyEnd*/, Value /*r0Val*/,
                                      Value /*c0Val*/) {
          Value z32 = arith::ConstantIntOp::create(b, loc, 0, 32);
          auto getAcc = GetEnterOp::create(b, loc, chAcc);
          auto putD = PutEnterOp::create(b, loc, chD);
          Value srcAcc = makeStaticSubview2D(b, loc, getAcc.getBuffers()[0], 0,
                                             0, rows, cols);
          Value dstD = makeStaticSubview2D(b, loc, putD.getBuffers()[0], 0, 0,
                                           rows, cols);
          emitSignedRelu(b, loc, z32, srcAcc, dstD);
          GetExitOp::create(b, loc, chAcc, getAcc.getToken(),
                            {AsyncOpKind::RVV});
          PutExitOp::create(b, loc, chD, putD.getToken(), {AsyncOpKind::RVV});
        });
      }
      tileBase += oSeg.count * iSeg.count;
    }
  }
  return success();
}

struct PanelSpec {
  int64_t kOffset = 0;
  int64_t width = 0;
};

struct TaskDescriptor {
  std::string kind;
  int64_t tile = 0, lane = 0, groupId = -1;
  int64_t m = 0, n = 0, rows = 0, cols = 0;
  int64_t panel = -1, k = 0, width = 0;
  int64_t aReaders = 1, bReaders = 1;
  bool sharedA = false, sharedB = false;
  int64_t sharedChannelKey = -1;
  bool isFirstDotOfTile = false;
  bool isLastDotOfTile = false;
};

struct SimSlotPlan {
  int64_t nextGen = 0;
  Id lastPublish = -1;
  std::vector<Id> lastReleases;
};

// Each role on a lane has a single owner across all K panels and all ring
// generations. Zero/C initialization and every dot on an ACC stay together.
enum Role { Matrix, Vector, LoadC, LoadA, LoadB, Shared, Store, NumRoles };
using LaneOwners = std::array<Id, NumRoles>;
using Partition = std::vector<LaneOwners>;

Role getRole(const TaskDescriptor &td) {
  if (td.kind == "zero" || td.kind == "matmul")
    return Matrix;
  if (td.kind == "relu")
    return Vector;
  if (td.kind == "load_c")
    return LoadC;
  if (td.kind == "store")
    return Store;
  if (td.sharedA || td.sharedB)
    return Shared;
  return td.kind == "load_a" ? LoadA : LoadB;
}

Partition legacyPartition(const Machine &machine, Id numLanes) {
  auto issuers = [&](const char *resource) {
    auto it = machine.resources.find(resource);
    return it == machine.resources.end() ? 1 : it->second.numIssuers;
  };
  Id copies = issuers("copy");
  auto copy = machine.resources.find("copy");
  Partition owners(numLanes);
  for (Id lane = 0; lane < numLanes; ++lane) {
    auto &o = owners[lane];
    o[Matrix] = lane % issuers("matrix");
    o[Vector] = lane % issuers("vector");
    o[LoadC] = lane * 3 % copies;
    o[LoadA] = o[LoadB] = (lane * 3 + 1) % copies;
    o[Shared] = (lane * 3 + 2) % copies;
    // Keep every generation of a lane on one writeback FIFO. Missing
    // resources are diagnosed by the scheduler before stream emission.
    o[Store] =
        copy == machine.resources.end()
            ? copies
            : copy->second.issuerIndex(true, lane % copy->second.numStorers);
  }
  return owners;
}

// Place indivisible groups in critical-path order, balancing the cumulative
// service demand on each issuer. Ordered maps make equal priorities stable.
void balancePartition(const Graph &graph, const Machine &machine,
                      const DenseMap<Id, TaskDescriptor> &tasks,
                      ArrayRef<TaskPriority> priorities, Partition &owners) {
  using Group = std::pair<Id, Role>;
  std::map<std::string, std::map<Group, TaskPriority>> demand;
  for (const auto &[id, td] : tasks) {
    // Writeback issuers are disjoint from the load pool.
    if (getRole(td) == Store)
      continue;
    auto &group = demand[graph.nodes[id].resource][{td.lane, getRole(td)}];
    group.rank = std::max(group.rank, priorities[id].rank);
    group.service += priorities[id].service;
  }
  for (const auto &[name, groups] : demand) {
    Id count = machine.resources.at(name).numIssuers;
    if (count == 1)
      continue;
    std::vector<std::pair<Group, TaskPriority>> order(groups.begin(),
                                                      groups.end());
    llvm::stable_sort(order, [](const auto &a, const auto &b) {
      return std::tie(a.second.rank, a.second.service) >
             std::tie(b.second.rank, b.second.service);
    });
    std::vector<Id> load(count);
    for (const auto &[key, cost] : order) {
      auto it = std::min_element(load.begin(), load.end());
      owners[key.first][key.second] = it - load.begin();
      *it += cost.service;
    }
  }
}

LogicalResult emitListSchedule(func::FuncOp fn, const ExtractedGemm &gemm,
                               const SchedulerConfig &cfg,
                               const Partition &owners,
                               Partition *alternative) {
  const GemmSpec &spec = gemm.spec;
  MLIRContext *ctx = fn.getContext();
  int64_t mt = llvm::divideCeil(spec.m, cfg.tm);
  int64_t nt = llvm::divideCeil(spec.n, cfg.tn);
  int64_t tileCount = mt * nt;
  bool nm = cfg.order == "nm";
  int64_t inner = nm ? mt : nt;
  int64_t effDepth = (cfg.pipeline == "serial" || cfg.pipeline == "inter" ||
                      gemm.sharedScratch)
                         ? 1
                         : cfg.depth;
  int64_t numLanes = owners.size();

  SmallVector<PanelSpec> panels;
  for (const PanelSegment &seg : gemm.segments) {
    for (int64_t j = 0; j < seg.count; ++j)
      panels.push_back({seg.kBegin + j * seg.width, seg.width});
  }
  int64_t panelCount = panels.size();

  Graph graph;
  graph.tileCount = tileCount;
  graph.panelCount = panelCount;
  DenseMap<Id, TaskDescriptor> taskMeta;

  // A shared ring can be reused only by the same producer and exactly
  // the same set of consumer streams. Reuse this decision during emission.
  struct RingSharedKey {
    bool isA = false;
    int64_t ownerLane = 0;
    int64_t copyIss = 0;
    std::vector<int64_t> matIssuers;
    bool operator<(const RingSharedKey &o) const {
      return std::tie(isA, ownerLane, copyIss, matIssuers) <
             std::tie(o.isA, o.ownerLane, o.copyIss, o.matIssuers);
    }
  };
  struct RingChannelPlan {
    int64_t sharedIndex = -1;
    int64_t baseSlot = 0;
    int64_t nextStep = 0;
    Id lastRes = -1;
    Id lastLoad = -1;
    int64_t lastGroupId = -1;
    SmallVector<Id> prevGroupDots;
  };

  std::vector<SimSlotPlan> aSlots;
  std::vector<SimSlotPlan> bSlots;
  auto allocARing = [&]() -> RingChannelPlan {
    RingChannelPlan ch;
    ch.baseSlot = static_cast<int64_t>(aSlots.size());
    aSlots.resize(aSlots.size() + effDepth);
    return ch;
  };
  auto allocBRing = [&]() -> RingChannelPlan {
    RingChannelPlan ch;
    ch.baseSlot = static_cast<int64_t>(bSlots.size());
    bSlots.resize(bSlots.size() + effDepth);
    return ch;
  };

  std::vector<RingChannelPlan> privACh(numLanes), privBCh(numLanes);
  for (int64_t l = 0; l < numLanes; ++l) {
    privACh[l] = allocARing();
    privBCh[l] = allocBRing();
  }
  std::map<RingSharedKey, RingChannelPlan> sharedRingCh;
  std::vector<bool> sharedIsA;
  std::map<Id, Id> groupToSharedCh;
  auto getSharedRing = [&](bool isA, int64_t ownerLane,
                           ArrayRef<int64_t> lanes) -> RingChannelPlan & {
    std::set<int64_t> mSet;
    for (int64_t ln : lanes)
      mSet.insert(owners[ln][Matrix]);
    int64_t cIss = owners[ownerLane][Shared];
    RingSharedKey key{isA, ownerLane, cIss,
                      std::vector<int64_t>(mSet.begin(), mSet.end())};
    auto it = sharedRingCh.find(key);
    if (it == sharedRingCh.end()) {
      it = sharedRingCh.emplace(key, isA ? allocARing() : allocBRing()).first;
      it->second.sharedIndex = sharedIsA.size();
      sharedIsA.push_back(isA);
    }
    return it->second;
  };

  std::vector<SimSlotPlan> accSlots(numLanes);
  std::vector<Id> prevLaneStore(numLanes, -1);
  Id serialBarrier = -1;

  auto addNode = [&](Node n) -> Id {
    if (cfg.pipeline == "serial" && !n.resource.empty() && serialBarrier >= 0)
      n.deps.push_back(serialBarrier);
    llvm::sort(n.deps);
    n.deps.erase(std::unique(n.deps.begin(), n.deps.end()), n.deps.end());
    Id id = static_cast<Id>(graph.nodes.size());
    bool isHw = !n.resource.empty();
    graph.nodes.push_back(std::move(n));
    if (cfg.pipeline == "serial" && isHw)
      serialBarrier = id;
    return id;
  };

  auto slotName = [](const char *role, int64_t s) {
    return std::string(role) + "[" + std::to_string(s) + "]";
  };

  int64_t nextReaderSource = 1;
  int64_t nextGroupId = 0;

  for (int64_t base = 0; base < tileCount;) {
    int64_t groupLanes = std::min(numLanes, tileCount - base);
    if (cfg.reuse && inner > 1)
      groupLanes = std::min(groupLanes, inner - (base % inner));

    bool shareB = cfg.reuse && inner > 1 && groupLanes > 1 && nm;
    bool shareA = cfg.reuse && inner > 1 && groupLanes > 1 && !nm;
    int64_t curGroupId = nextGroupId++;

    struct TileInfo {
      int64_t t, lane, m, n, rows, cols, accSlot;
      int64_t accCurGen = -1;
      Id prevAccHwNode = -1;
    };
    SmallVector<TileInfo> group;
    for (int64_t l = 0; l < groupLanes; ++l) {
      int64_t t = base + l;
      int64_t outerId = t / inner, innerId = t % inner;
      int64_t m = nm ? innerId : outerId;
      int64_t n = nm ? outerId : innerId;
      int64_t rows = std::min(cfg.tm, spec.m - m * cfg.tm);
      int64_t cols = std::min(cfg.tn, spec.n - n * cfg.tn);
      group.push_back(
          {t, t % numLanes, m, n, rows, cols, t % numLanes, -1, -1});
    }

    // 1. Seed accumulators (`load_c` on copy or `zero` on matrix).
    for (TileInfo &ti : group) {
      SimSlotPlan &sp = accSlots[ti.accSlot];
      int64_t g0 = sp.nextGen++;
      Node res;
      res.kind = "reserve";
      res.buffer = slotName("ACC", ti.accSlot);
      res.slot = ti.accSlot;
      res.generation = g0;
      res.readers = 1;
      res.m = ti.m;
      res.n = ti.n;
      res.deps = sp.lastReleases;
      if (prevLaneStore[ti.lane] >= 0)
        res.deps.push_back(prevLaneStore[ti.lane]);
      sp.lastReleases.clear();
      Id resId = addNode(std::move(res));

      Node seed;
      seed.kind = spec.zero ? "zero" : "load_c";
      seed.resource = spec.zero ? "matrix" : "copy";
      seed.m = ti.m;
      seed.n = ti.n;
      seed.rows = ti.rows;
      seed.cols = ti.cols;
      seed.work = ti.rows * ti.cols * 4;
      seed.deps = {resId};
      if (prevLaneStore[ti.lane] >= 0)
        seed.deps.push_back(prevLaneStore[ti.lane]);
      Id seedId = addNode(std::move(seed));

      TaskDescriptor td;
      td.kind = spec.zero ? "zero" : "load_c";
      td.tile = ti.t;
      td.lane = ti.lane;
      td.groupId = curGroupId;
      td.m = ti.m;
      td.n = ti.n;
      td.rows = ti.rows;
      td.cols = ti.cols;
      td.isLastDotOfTile = (panelCount == 0);
      taskMeta[seedId] = td;

      ti.accCurGen = g0;
      ti.prevAccHwNode = seedId;

      if (!spec.zero || panelCount == 0) {
        Node pub;
        pub.kind = "publish";
        pub.buffer = slotName("ACC", ti.accSlot);
        pub.slot = ti.accSlot;
        pub.generation = g0;
        pub.readers = 1;
        pub.m = ti.m;
        pub.n = ti.n;
        pub.deps = {resId, seedId};
        sp.lastPublish = addNode(std::move(pub));
      }
    }

    // 2. K-panel loads (`load_a`, `load_b`) and `matmul` contractions.
    SmallVector<int64_t> groupLaneIds;
    for (const TileInfo &ti : group)
      groupLaneIds.push_back(ti.lane);

    RingChannelPlan *shared = nullptr;
    if (panelCount && (shareA || shareB)) {
      shared = &getSharedRing(shareA, group.front().lane, groupLaneIds);
      groupToSharedCh[curGroupId] = shared->sharedIndex;
    }

    for (int64_t pIdx = 0; pIdx < panelCount; ++pIdx) {
      const PanelSpec &ps = panels[pIdx];

      SmallVector<Id> pubANodes(groupLanes, -1), loadANodes(groupLanes, -1);
      SmallVector<int64_t> panelASlot(groupLanes, -1),
          panelAGen(groupLanes, -1);
      SmallVector<RingChannelPlan *> aChForLane(groupLanes, nullptr);

      if (shareA) {
        const TileInfo &first = group.front();
        RingChannelPlan &ch = *shared;
        int64_t sl = ch.baseSlot + ((ch.nextStep++) % effDepth);
        SimSlotPlan &sp = aSlots[sl];
        int64_t gen = sp.nextGen++;
        Node res;
        res.kind = "reserve";
        res.buffer = slotName("A", sl);
        res.slot = sl;
        res.generation = gen;
        res.readers = groupLanes;
        res.m = first.m;
        res.n = first.n;
        res.panel = pIdx;
        res.k = ps.kOffset;
        res.deps = sp.lastReleases;
        if (prevLaneStore[first.lane] >= 0)
          res.deps.push_back(prevLaneStore[first.lane]);
        if (ch.lastRes >= 0)
          res.deps.push_back(ch.lastRes);
        sp.lastReleases.clear();
        Id resId = addNode(std::move(res));

        Node ld;
        ld.kind = "load_a";
        ld.resource = "copy";
        ld.m = first.m;
        ld.n = first.n;
        ld.panel = pIdx;
        ld.k = ps.kOffset;
        ld.rows = first.rows;
        ld.width = ps.width;
        ld.work = first.rows * ps.width;
        ld.deps = {resId};
        if (ch.lastLoad >= 0)
          ld.deps.push_back(ch.lastLoad);
        Id ldId = addNode(std::move(ld));
        ch.lastRes = resId;
        ch.lastLoad = ldId;

        TaskDescriptor td;
        td.kind = "load_a";
        td.tile = first.t;
        td.lane = first.lane;
        td.groupId = curGroupId;
        td.m = first.m;
        td.n = first.n;
        td.rows = first.rows;
        td.panel = pIdx;
        td.k = ps.kOffset;
        td.width = ps.width;
        td.aReaders = groupLanes;
        td.sharedA = true;
        taskMeta[ldId] = td;

        Node pub;
        pub.kind = "publish";
        pub.buffer = slotName("A", sl);
        pub.slot = sl;
        pub.generation = gen;
        pub.readers = groupLanes;
        pub.m = first.m;
        pub.n = first.n;
        pub.panel = pIdx;
        pub.deps = {resId, ldId};
        Id pubId = addNode(std::move(pub));
        sp.lastPublish = pubId;

        for (int64_t l = 0; l < groupLanes; ++l) {
          pubANodes[l] = pubId;
          loadANodes[l] = ldId;
          panelASlot[l] = sl;
          panelAGen[l] = gen;
          aChForLane[l] = &ch;
        }
      } else {
        for (int64_t l = 0; l < groupLanes; ++l) {
          const TileInfo &ti = group[l];
          RingChannelPlan &ch = privACh[ti.lane];
          int64_t sl = ch.baseSlot + ((ch.nextStep++) % effDepth);
          SimSlotPlan &sp = aSlots[sl];
          int64_t gen = sp.nextGen++;
          Node res;
          res.kind = "reserve";
          res.buffer = slotName("A", sl);
          res.slot = sl;
          res.generation = gen;
          res.readers = 1;
          res.m = ti.m;
          res.n = ti.n;
          res.panel = pIdx;
          res.k = ps.kOffset;
          res.deps = sp.lastReleases;
          if (prevLaneStore[ti.lane] >= 0)
            res.deps.push_back(prevLaneStore[ti.lane]);
          if (ch.lastRes >= 0)
            res.deps.push_back(ch.lastRes);
          sp.lastReleases.clear();
          Id resId = addNode(std::move(res));

          Node ld;
          ld.kind = "load_a";
          ld.resource = "copy";
          ld.m = ti.m;
          ld.n = ti.n;
          ld.panel = pIdx;
          ld.k = ps.kOffset;
          ld.rows = ti.rows;
          ld.width = ps.width;
          ld.work = ti.rows * ps.width;
          ld.deps = {resId};
          if (ch.lastLoad >= 0)
            ld.deps.push_back(ch.lastLoad);
          Id ldId = addNode(std::move(ld));
          ch.lastRes = resId;
          ch.lastLoad = ldId;

          TaskDescriptor td;
          td.kind = "load_a";
          td.tile = ti.t;
          td.lane = ti.lane;
          td.groupId = curGroupId;
          td.m = ti.m;
          td.n = ti.n;
          td.rows = ti.rows;
          td.panel = pIdx;
          td.k = ps.kOffset;
          td.width = ps.width;
          td.aReaders = 1;
          taskMeta[ldId] = td;

          Node pub;
          pub.kind = "publish";
          pub.buffer = slotName("A", sl);
          pub.slot = sl;
          pub.generation = gen;
          pub.readers = 1;
          pub.m = ti.m;
          pub.n = ti.n;
          pub.panel = pIdx;
          pub.deps = {resId, ldId};
          Id pubId = addNode(std::move(pub));
          sp.lastPublish = pubId;

          pubANodes[l] = pubId;
          loadANodes[l] = ldId;
          panelASlot[l] = sl;
          panelAGen[l] = gen;
          aChForLane[l] = &ch;
        }
      }

      SmallVector<Id> pubBNodes(groupLanes, -1), loadBNodes(groupLanes, -1);
      SmallVector<int64_t> panelBSlot(groupLanes, -1),
          panelBGen(groupLanes, -1);
      SmallVector<RingChannelPlan *> bChForLane(groupLanes, nullptr);

      if (shareB) {
        const TileInfo &first = group.front();
        RingChannelPlan &ch = *shared;
        int64_t sl = ch.baseSlot + ((ch.nextStep++) % effDepth);
        SimSlotPlan &sp = bSlots[sl];
        int64_t gen = sp.nextGen++;
        Node res;
        res.kind = "reserve";
        res.buffer = slotName("B", sl);
        res.slot = sl;
        res.generation = gen;
        res.readers = groupLanes;
        res.m = first.m;
        res.n = first.n;
        res.panel = pIdx;
        res.k = ps.kOffset;
        res.deps = sp.lastReleases;
        if (prevLaneStore[first.lane] >= 0)
          res.deps.push_back(prevLaneStore[first.lane]);
        if (ch.lastRes >= 0)
          res.deps.push_back(ch.lastRes);
        sp.lastReleases.clear();
        Id resId = addNode(std::move(res));

        Node ld;
        ld.kind = "load_b";
        ld.resource = "copy";
        ld.m = first.m;
        ld.n = first.n;
        ld.panel = pIdx;
        ld.k = ps.kOffset;
        ld.cols = first.cols;
        ld.width = ps.width;
        ld.work = first.cols * ps.width;
        ld.deps = {resId};
        if (ch.lastLoad >= 0)
          ld.deps.push_back(ch.lastLoad);
        Id ldId = addNode(std::move(ld));
        ch.lastRes = resId;
        ch.lastLoad = ldId;

        TaskDescriptor td;
        td.kind = "load_b";
        td.tile = first.t;
        td.lane = first.lane;
        td.groupId = curGroupId;
        td.m = first.m;
        td.n = first.n;
        td.cols = first.cols;
        td.panel = pIdx;
        td.k = ps.kOffset;
        td.width = ps.width;
        td.bReaders = groupLanes;
        td.sharedB = true;
        taskMeta[ldId] = td;

        Node pub;
        pub.kind = "publish";
        pub.buffer = slotName("B", sl);
        pub.slot = sl;
        pub.generation = gen;
        pub.readers = groupLanes;
        pub.m = first.m;
        pub.n = first.n;
        pub.panel = pIdx;
        pub.deps = {resId, ldId};
        Id pubId = addNode(std::move(pub));
        sp.lastPublish = pubId;

        for (int64_t l = 0; l < groupLanes; ++l) {
          pubBNodes[l] = pubId;
          loadBNodes[l] = ldId;
          panelBSlot[l] = sl;
          panelBGen[l] = gen;
          bChForLane[l] = &ch;
        }
      } else {
        for (int64_t l = 0; l < groupLanes; ++l) {
          const TileInfo &ti = group[l];
          RingChannelPlan &ch = privBCh[ti.lane];
          int64_t sl = ch.baseSlot + ((ch.nextStep++) % effDepth);
          SimSlotPlan &sp = bSlots[sl];
          int64_t gen = sp.nextGen++;
          Node res;
          res.kind = "reserve";
          res.buffer = slotName("B", sl);
          res.slot = sl;
          res.generation = gen;
          res.readers = 1;
          res.m = ti.m;
          res.n = ti.n;
          res.panel = pIdx;
          res.k = ps.kOffset;
          res.deps = sp.lastReleases;
          if (prevLaneStore[ti.lane] >= 0)
            res.deps.push_back(prevLaneStore[ti.lane]);
          if (ch.lastRes >= 0)
            res.deps.push_back(ch.lastRes);
          sp.lastReleases.clear();
          Id resId = addNode(std::move(res));

          Node ld;
          ld.kind = "load_b";
          ld.resource = "copy";
          ld.m = ti.m;
          ld.n = ti.n;
          ld.panel = pIdx;
          ld.k = ps.kOffset;
          ld.cols = ti.cols;
          ld.width = ps.width;
          ld.work = ti.cols * ps.width;
          ld.deps = {resId};
          if (ch.lastLoad >= 0)
            ld.deps.push_back(ch.lastLoad);
          Id ldId = addNode(std::move(ld));
          ch.lastRes = resId;
          ch.lastLoad = ldId;

          TaskDescriptor td;
          td.kind = "load_b";
          td.tile = ti.t;
          td.lane = ti.lane;
          td.groupId = curGroupId;
          td.m = ti.m;
          td.n = ti.n;
          td.cols = ti.cols;
          td.panel = pIdx;
          td.k = ps.kOffset;
          td.width = ps.width;
          td.bReaders = 1;
          taskMeta[ldId] = td;

          Node pub;
          pub.kind = "publish";
          pub.buffer = slotName("B", sl);
          pub.slot = sl;
          pub.generation = gen;
          pub.readers = 1;
          pub.m = ti.m;
          pub.n = ti.n;
          pub.panel = pIdx;
          pub.deps = {resId, ldId};
          Id pubId = addNode(std::move(pub));
          sp.lastPublish = pubId;

          pubBNodes[l] = pubId;
          loadBNodes[l] = ldId;
          panelBSlot[l] = sl;
          panelBGen[l] = gen;
          bChForLane[l] = &ch;
        }
      }

      // Matmul contractions for each tile in `group`.
      SmallVector<Id> curGroupPanelDots;
      for (int64_t l = 0; l < groupLanes; ++l) {
        TileInfo &ti = group[l];
        SimSlotPlan &accSp = accSlots[ti.accSlot];
        RingChannelPlan *chAPlan = aChForLane[l];
        RingChannelPlan *chBPlan = bChForLane[l];

        int64_t rdrA = nextReaderSource++;
        Node acqA;
        acqA.kind = "acquire";
        acqA.source = rdrA;
        acqA.buffer = slotName("A", panelASlot[l]);
        acqA.slot = panelASlot[l];
        acqA.generation = panelAGen[l];
        acqA.readers = shareA ? groupLanes : 1;
        acqA.m = ti.m;
        acqA.n = ti.n;
        acqA.panel = pIdx;
        acqA.deps = {pubANodes[l]};
        if (chAPlan->lastGroupId >= 0 && chAPlan->lastGroupId != curGroupId)
          llvm::append_range(acqA.deps, chAPlan->prevGroupDots);
        Id acqAId = addNode(std::move(acqA));

        int64_t rdrB = nextReaderSource++;
        Node acqB;
        acqB.kind = "acquire";
        acqB.source = rdrB;
        acqB.buffer = slotName("B", panelBSlot[l]);
        acqB.slot = panelBSlot[l];
        acqB.generation = panelBGen[l];
        acqB.readers = shareB ? groupLanes : 1;
        acqB.m = ti.m;
        acqB.n = ti.n;
        acqB.panel = pIdx;
        acqB.deps = {pubBNodes[l]};
        if (chBPlan->lastGroupId >= 0 && chBPlan->lastGroupId != curGroupId)
          llvm::append_range(acqB.deps, chBPlan->prevGroupDots);
        Id acqBId = addNode(std::move(acqB));

        Id modAccId = -1;
        int64_t fromAccGen = ti.accCurGen;
        if (!spec.zero && pIdx == 0) {
          int64_t nextGen = accSp.nextGen++;
          Node mod;
          mod.kind = "modify_enter";
          mod.buffer = slotName("ACC", ti.accSlot);
          mod.slot = ti.accSlot;
          mod.fromGeneration = fromAccGen;
          mod.generation = nextGen;
          mod.readers = 1;
          mod.m = ti.m;
          mod.n = ti.n;
          mod.panel = pIdx;
          mod.deps = {accSp.lastPublish};
          modAccId = addNode(std::move(mod));
          ti.accCurGen = nextGen;
        }

        Node dot;
        dot.kind = "matmul";
        dot.resource = "matrix";
        dot.m = ti.m;
        dot.n = ti.n;
        dot.panel = pIdx;
        dot.k = ps.kOffset;
        dot.rows = ti.rows;
        dot.cols = ti.cols;
        dot.width = ps.width;
        dot.work = ti.rows * ti.cols * ps.width;
        dot.inputA = loadANodes[l];
        dot.inputB = loadBNodes[l];
        dot.deps = {acqAId, acqBId};
        if (modAccId >= 0)
          dot.deps.push_back(modAccId);
        if (ti.prevAccHwNode >= 0)
          dot.deps.push_back(ti.prevAccHwNode);
        Id dotId = addNode(std::move(dot));
        ti.prevAccHwNode = dotId;
        curGroupPanelDots.push_back(dotId);
        if (pIdx + 1 == panelCount) {
          if (!shareA) {
            chAPlan->lastGroupId = curGroupId;
            chAPlan->prevGroupDots = {dotId};
          }
          if (!shareB) {
            chBPlan->lastGroupId = curGroupId;
            chBPlan->prevGroupDots = {dotId};
          }
        }

        TaskDescriptor td;
        td.kind = "matmul";
        td.tile = ti.t;
        td.lane = ti.lane;
        td.groupId = curGroupId;
        td.m = ti.m;
        td.n = ti.n;
        td.rows = ti.rows;
        td.cols = ti.cols;
        td.panel = pIdx;
        td.k = ps.kOffset;
        td.width = ps.width;
        td.aReaders = shareA ? groupLanes : 1;
        td.bReaders = shareB ? groupLanes : 1;
        td.sharedA = shareA;
        td.sharedB = shareB;
        td.isFirstDotOfTile = (pIdx == 0);
        td.isLastDotOfTile = (pIdx + 1 == panelCount);
        taskMeta[dotId] = td;

        Node relA;
        relA.kind = "release";
        relA.source = rdrA;
        relA.buffer = slotName("A", panelASlot[l]);
        relA.slot = panelASlot[l];
        relA.generation = panelAGen[l];
        relA.readers = shareA ? groupLanes : 1;
        relA.m = ti.m;
        relA.n = ti.n;
        relA.panel = pIdx;
        relA.deps = {acqAId, dotId};
        aSlots[panelASlot[l]].lastReleases.push_back(addNode(std::move(relA)));

        Node relB;
        relB.kind = "release";
        relB.source = rdrB;
        relB.buffer = slotName("B", panelBSlot[l]);
        relB.slot = panelBSlot[l];
        relB.generation = panelBGen[l];
        relB.readers = shareB ? groupLanes : 1;
        relB.m = ti.m;
        relB.n = ti.n;
        relB.panel = pIdx;
        relB.deps = {acqBId, dotId};
        bSlots[panelBSlot[l]].lastReleases.push_back(addNode(std::move(relB)));

        if (pIdx + 1 == panelCount) {
          Node pubAcc;
          pubAcc.kind = "publish";
          pubAcc.buffer = slotName("ACC", ti.accSlot);
          pubAcc.slot = ti.accSlot;
          pubAcc.generation = ti.accCurGen;
          pubAcc.readers = 1;
          pubAcc.m = ti.m;
          pubAcc.n = ti.n;
          pubAcc.panel = pIdx;
          pubAcc.deps = {dotId};
          accSp.lastPublish = addNode(std::move(pubAcc));
        }
      }
      if (pIdx + 1 == panelCount) {
        if (shareA && aChForLane[0]) {
          aChForLane[0]->lastGroupId = curGroupId;
          aChForLane[0]->prevGroupDots = curGroupPanelDots;
        }
        if (shareB && bChForLane[0]) {
          bChForLane[0]->lastGroupId = curGroupId;
          bChForLane[0]->prevGroupDots = curGroupPanelDots;
        }
      }
    }

    // 3. Optional ReLU on `vector` and output writeback `store` on `copy`.
    for (TileInfo &ti : group) {
      SimSlotPlan &accSp = accSlots[ti.accSlot];
      if (spec.relu) {
        int64_t fromGen = ti.accCurGen;
        int64_t reluGen = accSp.nextGen++;
        Node mod;
        mod.kind = "modify_enter";
        mod.buffer = slotName("ACC", ti.accSlot);
        mod.slot = ti.accSlot;
        mod.fromGeneration = fromGen;
        mod.generation = reluGen;
        mod.readers = 1;
        mod.m = ti.m;
        mod.n = ti.n;
        mod.deps = {accSp.lastPublish};
        Id modId = addNode(std::move(mod));

        Node reluNode;
        reluNode.kind = "relu";
        reluNode.resource = "vector";
        reluNode.m = ti.m;
        reluNode.n = ti.n;
        reluNode.rows = ti.rows;
        reluNode.cols = ti.cols;
        reluNode.work = ti.rows * ti.cols;
        reluNode.deps = {modId, ti.prevAccHwNode};
        Id reluId = addNode(std::move(reluNode));

        TaskDescriptor td;
        td.kind = "relu";
        td.tile = ti.t;
        td.lane = ti.lane;
        td.groupId = curGroupId;
        td.m = ti.m;
        td.n = ti.n;
        td.rows = ti.rows;
        td.cols = ti.cols;
        taskMeta[reluId] = td;

        Node pub;
        pub.kind = "publish";
        pub.buffer = slotName("ACC", ti.accSlot);
        pub.slot = ti.accSlot;
        pub.generation = reluGen;
        pub.readers = 1;
        pub.m = ti.m;
        pub.n = ti.n;
        pub.deps = {modId, reluId};
        accSp.lastPublish = addNode(std::move(pub));
        ti.accCurGen = reluGen;
        ti.prevAccHwNode = reluId;
      }

      int64_t rdrD = nextReaderSource++;
      Node acqD;
      acqD.kind = "acquire";
      acqD.source = rdrD;
      acqD.buffer = slotName("ACC", ti.accSlot);
      acqD.slot = ti.accSlot;
      acqD.generation = ti.accCurGen;
      acqD.readers = 1;
      acqD.m = ti.m;
      acqD.n = ti.n;
      acqD.deps = {accSp.lastPublish};
      Id acqDId = addNode(std::move(acqD));

      Node st;
      st.kind = "store";
      st.resource = "copy";
      st.m = ti.m;
      st.n = ti.n;
      st.rows = ti.rows;
      st.cols = ti.cols;
      st.work = ti.rows * ti.cols * 4;
      st.deps = {acqDId, ti.prevAccHwNode};
      Id stId = addNode(std::move(st));

      TaskDescriptor td;
      td.kind = "store";
      td.tile = ti.t;
      td.lane = ti.lane;
      td.groupId = curGroupId;
      td.m = ti.m;
      td.n = ti.n;
      td.rows = ti.rows;
      td.cols = ti.cols;
      taskMeta[stId] = td;

      Node relD;
      relD.kind = "release";
      relD.source = rdrD;
      relD.buffer = slotName("ACC", ti.accSlot);
      relD.slot = ti.accSlot;
      relD.generation = ti.accCurGen;
      relD.readers = 1;
      relD.m = ti.m;
      relD.n = ti.n;
      relD.deps = {acqDId, stId};
      accSp.lastReleases.push_back(addNode(std::move(relD)));
      prevLaneStore[ti.lane] = stId;
    }

    base += groupLanes;
  }

  Schedule sched;
  std::vector<TaskPriority> priorities;
  if (std::string err = scheduleGraphStatic(
          graph, cfg.machine, sched, alternative ? &priorities : nullptr);
      !err.empty())
    return fn.emitError("cannot statically schedule ARef program: ") << err;

  if (alternative) {
    *alternative = owners;
    balancePartition(graph, cfg.machine, taskMeta, priorities, *alternative);
  }

  // Keep the scheduler's issue order within each final stream, but pin
  // complete channels and accumulator chains to their selected owners.
  SmallVector<Id> ordered;
  for (const auto &[id, td] : taskMeta)
    ordered.push_back(id);
  llvm::sort(ordered, [&](Id a, Id b) {
    return sched.placements[a].sequence < sched.placements[b].sequence;
  });
  sched.streams.clear();
  for (Id id : ordered) {
    const auto &td = taskMeta.at(id);
    Id issuer = owners[td.lane][getRole(td)];
    sched.streams[{graph.nodes[id].resource, issuer}].push_back(id);
  }

  // Count which lanes actually perform private A / private B loads.
  std::vector<bool> laneHasPrivA(numLanes, false),
      laneHasPrivB(numLanes, false);
  for (const auto &[id, td] : taskMeta) {
    if (td.kind == "load_a" && !td.sharedA)
      laneHasPrivA[td.lane] = true;
    if (td.kind == "load_b" && !td.sharedB)
      laneHasPrivB[td.lane] = true;
  }

  // Materialize `aref.program` MLIR!
  OpBuilder b(ctx);
  Location loc = fn.getLoc();
  Value argA = fn.getArgument(0);
  Value argB = fn.getArgument(1);
  Value argOut = fn.getArguments().back();
  Value argC = !spec.zero ? fn.getArgument(2) : Value();

  int64_t maxRows = std::min(cfg.tm, spec.m);
  int64_t maxCols = std::min(cfg.tn, spec.n);
  int64_t maxK = std::max<int64_t>(1, gemm.maxPanelWidth);

  fn.front().clear();
  b.setInsertionPointToStart(&fn.front());
  Value logicalB = argB;
  auto bArgTy = cast<MemRefType>(argB.getType());
  if (spec.nk && bArgTy.getLayout().isIdentity()) {
    logicalB = memref::TransposeOp::create(
        b, loc, argB,
        AffineMapAttr::get(
            AffineMap::getPermutationMap(ArrayRef<unsigned>{1, 0}, ctx)));
  }

  auto prog = ProgramOp::create(b, loc, machineToAttr(ctx, cfg.machine));
  prog->setAttr("aref.pipeline", b.getStringAttr(cfg.pipeline));
  prog->setAttr("aref.order", b.getStringAttr(cfg.order));
  prog->setAttr("aref.tile_m", b.getI64IntegerAttr(cfg.tm));
  prog->setAttr("aref.tile_n", b.getI64IntegerAttr(cfg.tn));
  prog->setAttr("aref.depth", b.getI64IntegerAttr(cfg.depth));
  prog->setAttr("aref.window", b.getI64IntegerAttr(cfg.window));
  prog->setAttr("aref.reuse", b.getBoolAttr(cfg.reuse));
  func::ReturnOp::create(b, loc);

  Block *pBlock = b.createBlock(&prog.getBody());
  b.setInsertionPointToStart(pBlock);

  SmallVector<Value> chC(numLanes), chA(numLanes), chB(numLanes),
      chAcc(numLanes), chD(numLanes);
  for (int64_t l = 0; l < numLanes; ++l) {
    if (!spec.zero)
      chC[l] = createMultiBufferChannel(b, loc, 1, maxRows, maxCols,
                                        b.getI32Type(), "C");
    if (spec.k > 0 && laneHasPrivA[l])
      chA[l] = createMultiBufferChannel(b, loc, effDepth, maxRows, maxK,
                                        b.getI8Type(), "A");
    if (spec.k > 0 && laneHasPrivB[l])
      chB[l] = createMultiBufferChannel(b, loc, effDepth, maxK, maxCols,
                                        b.getI8Type(), "B");
    chAcc[l] = createMultiBufferChannel(b, loc, 1, maxRows, maxCols,
                                        b.getI32Type(), "ACC");
    if (spec.relu)
      chD[l] = createMultiBufferChannel(b, loc, 1, maxRows, maxCols,
                                        b.getI32Type(), "D");
  }

  SmallVector<Value> chShared(sharedIsA.size());
  for (size_t i = 0; i < sharedIsA.size(); ++i) {
    if (sharedIsA[i])
      chShared[i] = createMultiBufferChannel(b, loc, effDepth, maxRows, maxK,
                                             b.getI8Type(), "A");
    else
      chShared[i] = createMultiBufferChannel(b, loc, effDepth, maxK, maxCols,
                                             b.getI8Type(), "B");
  }

  // Each lane owns an output channel, so its completion index advances
  // only once per lap. Wait once per participating issuer when a lane wraps.
  auto waitForPriorStore = [&](const TaskDescriptor &td) {
    if (td.tile < numLanes)
      return;
    Value prior =
        arith::ConstantIndexOp::create(b, loc, td.tile / numLanes - 1);
    WaitStoreOp::create(b, loc, spec.relu ? chD[td.lane] : chAcc[td.lane],
                        prior, /*window=*/1);
  };

  // Emit each non-empty `(resource, issuer)` stream as an `aref.with` block.
  for (const auto &[streamKey, taskIds] : sched.streams) {
    if (taskIds.empty())
      continue;
    const auto &[resName, issIdx] = streamKey;
    const Resource &resource = cfg.machine.resources.at(resName);
    bool storer = resName == "copy" && issIdx >= resource.numIssuers;
    Id local = storer ? issIdx - resource.numIssuers : issIdx;
    std::string engName =
        storer ? "storer" : cfg.machine.defaultEngineFor(resName);
    b.setInsertionPointToEnd(pBlock);
    auto withOp = WithOp::create(b, loc, FlatSymbolRefAttr::get(ctx, engName),
                                 b.getI64IntegerAttr(local));
    Block *sBlock = b.createBlock(&withOp.getBody());
    b.setInsertionPointToStart(sBlock);

    Value zeroI32;
    auto getZeroI32 = [&]() -> Value {
      if (!zeroI32) {
        OpBuilder::InsertionGuard g(b);
        b.setInsertionPointToStart(sBlock);
        zeroI32 = arith::ConstantIntOp::create(b, loc, 0, 32);
      }
      return zeroI32;
    };

    // For matrix streams, precount how many matmuls in THIS stream share each
    // `(groupId, panel)` so we open `get.enter` on the first use, read via
    // `aref.buffer` on intermediate uses, and close `get.exit` on the last use!
    std::map<std::pair<int64_t, int64_t>, int64_t> sharedTotalUses,
        sharedSeenUses;
    std::map<std::pair<int64_t, int64_t>, Value> liveSharedTok;
    if (resName == "matrix") {
      for (Id tid : taskIds) {
        const TaskDescriptor &td = taskMeta[tid];
        if (td.kind == "matmul" && (td.sharedA || td.sharedB))
          ++sharedTotalUses[{td.groupId, td.panel}];
      }
    }

    struct LiveAcc {
      Value token;
    };
    DenseMap<int64_t, LiveAcc> liveMatAcc;
    DenseSet<Id> startedTiles;

    // On zero-K C-initialized GEMMs (`K == 0 && !spec.zero`), `@rvm` has no
    // tasks in `sched.streams`, so we emit its pass-through C->ACC handoff in a
    // dedicated loop below if `panelCount == 0 && !spec.zero`.
    for (Id tid : taskIds) {
      const TaskDescriptor &td = taskMeta[tid];
      int64_t r0 = td.m * cfg.tm, c0 = td.n * cfg.tn;
      int64_t lane = td.lane;
      if (((resName == "copy" && !storer) || resName == "matrix") &&
          startedTiles.insert(td.tile).second)
        waitForPriorStore(td);

      if (td.kind == "load_c") {
        auto enter = PutEnterOp::create(b, loc, chC[lane]);
        Value src = makeStaticSubview2D(b, loc, argC, r0, c0, td.rows, td.cols);
        Value dst = makeStaticSubview2D(b, loc, enter.getBuffers()[0], 0, 0,
                                        td.rows, td.cols);
        memref::CopyOp::create(b, loc, src, dst);
        PutExitOp::create(b, loc, chC[lane], enter.getToken(),
                          {AsyncOpKind::DMALoad});
      } else if (td.kind == "load_a") {
        Value ref =
            td.sharedA ? chShared[groupToSharedCh.at(td.groupId)] : chA[lane];
        auto enter = PutEnterOp::create(b, loc, ref);
        Value src =
            makeStaticSubview2D(b, loc, argA, r0, td.k, td.rows, td.width);
        Value dst = makeStaticSubview2D(b, loc, enter.getBuffers()[0], 0, 0,
                                        td.rows, td.width);
        auto cp = memref::CopyOp::create(b, loc, src, dst);
        cp->setAttr("aref.panel", b.getI64IntegerAttr(td.panel));
        cp->setAttr("aref.n", b.getI64IntegerAttr(td.n));
        PutExitOp::create(b, loc, ref, enter.getToken(),
                          {AsyncOpKind::DMALoad});
      } else if (td.kind == "load_b") {
        Value ref =
            td.sharedB ? chShared[groupToSharedCh.at(td.groupId)] : chB[lane];
        auto enter = PutEnterOp::create(b, loc, ref);
        Value src =
            makeStaticSubview2D(b, loc, logicalB, td.k, c0, td.width, td.cols);
        Value dst = makeStaticSubview2D(b, loc, enter.getBuffers()[0], 0, 0,
                                        td.width, td.cols);
        auto cp = memref::CopyOp::create(b, loc, src, dst);
        cp->setAttr("aref.panel", b.getI64IntegerAttr(td.panel));
        cp->setAttr("aref.m", b.getI64IntegerAttr(td.m));
        PutExitOp::create(b, loc, ref, enter.getToken(),
                          {AsyncOpKind::DMALoad});
      } else if (td.kind == "store") {
        Value outRef = spec.relu ? chD[lane] : chAcc[lane];
        auto enter = GetEnterOp::create(b, loc, outRef);
        Value src = makeStaticSubview2D(b, loc, enter.getBuffers()[0], 0, 0,
                                        td.rows, td.cols);
        Value dst =
            makeStaticSubview2D(b, loc, argOut, r0, c0, td.rows, td.cols);
        memref::CopyOp::create(b, loc, src, dst);
        GetExitOp::create(b, loc, outRef, enter.getToken(),
                          {AsyncOpKind::DMAStore});
      } else if (td.kind == "zero") {
        auto enter = PutEnterOp::create(b, loc, chAcc[lane]);
        Value accView = makeStaticSubview2D(b, loc, enter.getBuffers()[0], 0, 0,
                                            td.rows, td.cols);
        auto fill = emitZeroFill(b, loc, getZeroI32(), accView);
        fill->setAttr("aref.m", b.getI64IntegerAttr(td.m));
        fill->setAttr("aref.n", b.getI64IntegerAttr(td.n));
        if (td.isLastDotOfTile)
          PutExitOp::create(b, loc, chAcc[lane], enter.getToken(),
                            {AsyncOpKind::RVMMMA});
        else
          liveMatAcc[td.tile] = LiveAcc{enter.getToken()};
      } else if (td.kind == "matmul") {
        if (td.isFirstDotOfTile && !liveMatAcc.count(td.tile)) {
          auto putAcc = PutEnterOp::create(b, loc, chAcc[lane]);
          auto getC = GetEnterOp::create(b, loc, chC[lane]);
          Value cView = makeStaticSubview2D(b, loc, getC.getBuffers()[0], 0, 0,
                                            td.rows, td.cols);
          Value accInit = makeStaticSubview2D(b, loc, putAcc.getBuffers()[0], 0,
                                              0, td.rows, td.cols);
          memref::CopyOp::create(b, loc, cView, accInit);
          GetExitOp::create(b, loc, chC[lane], getC.getToken(),
                            {AsyncOpKind::RVMMMA});
          liveMatAcc[td.tile] = LiveAcc{putAcc.getToken()};
        }
        Value accTok = liveMatAcc[td.tile].token;

        Value refA =
            td.sharedA ? chShared[groupToSharedCh.at(td.groupId)] : chA[lane];
        Value refB =
            td.sharedB ? chShared[groupToSharedCh.at(td.groupId)] : chB[lane];

        Value rawA, tokA;
        bool closeA = true;
        if (td.sharedA) {
          auto key = std::make_pair(td.groupId, td.panel);
          int64_t seen = ++sharedSeenUses[key];
          if (seen == 1) {
            auto ga = GetEnterOp::create(b, loc, refA);
            rawA = ga.getBuffers()[0];
            tokA = ga.getToken();
            liveSharedTok[key] = tokA;
          } else {
            tokA = liveSharedTok[key];
            rawA = BufferOp::create(b, loc, refA, tokA).getBuffers()[0];
          }
          closeA = (seen == sharedTotalUses[key]);
          if (closeA)
            liveSharedTok.erase(key);
        } else {
          auto ga = GetEnterOp::create(b, loc, refA);
          rawA = ga.getBuffers()[0];
          tokA = ga.getToken();
        }

        Value rawB, tokB;
        bool closeB = true;
        if (td.sharedB) {
          auto key = std::make_pair(td.groupId, td.panel);
          int64_t seen = ++sharedSeenUses[key];
          if (seen == 1) {
            auto gb = GetEnterOp::create(b, loc, refB);
            rawB = gb.getBuffers()[0];
            tokB = gb.getToken();
            liveSharedTok[key] = tokB;
          } else {
            tokB = liveSharedTok[key];
            rawB = BufferOp::create(b, loc, refB, tokB).getBuffers()[0];
          }
          closeB = (seen == sharedTotalUses[key]);
          if (closeB)
            liveSharedTok.erase(key);
        } else {
          auto gb = GetEnterOp::create(b, loc, refB);
          rawB = gb.getBuffers()[0];
          tokB = gb.getToken();
        }

        auto accBuf = BufferOp::create(b, loc, chAcc[lane], accTok);
        Value va = makeStaticSubview2D(b, loc, rawA, 0, 0, td.rows, td.width);
        Value vb = makeStaticSubview2D(b, loc, rawB, 0, 0, td.width, td.cols);
        Value vc = makeStaticSubview2D(b, loc, accBuf.getBuffers()[0], 0, 0,
                                       td.rows, td.cols);
        auto dot = emitSignedMatmul(b, loc, va, vb, vc);
        dot->setAttr("aref.panel", b.getI64IntegerAttr(td.panel));
        dot->setAttr("aref.m", b.getI64IntegerAttr(td.m));
        dot->setAttr("aref.n", b.getI64IntegerAttr(td.n));

        if (closeA)
          GetExitOp::create(b, loc, refA, tokA, {AsyncOpKind::RVMMMA});
        if (closeB)
          GetExitOp::create(b, loc, refB, tokB, {AsyncOpKind::RVMMMA});

        if (td.isLastDotOfTile) {
          PutExitOp::create(b, loc, chAcc[lane], accTok, {AsyncOpKind::RVMMMA});
          liveMatAcc.erase(td.tile);
        }
      } else if (td.kind == "relu") {
        auto getAcc = GetEnterOp::create(b, loc, chAcc[lane]);
        auto putD = PutEnterOp::create(b, loc, chD[lane]);
        Value srcAcc = makeStaticSubview2D(b, loc, getAcc.getBuffers()[0], 0, 0,
                                           td.rows, td.cols);
        Value dstD = makeStaticSubview2D(b, loc, putD.getBuffers()[0], 0, 0,
                                         td.rows, td.cols);
        auto reluOp = emitSignedRelu(b, loc, getZeroI32(), srcAcc, dstD);
        reluOp->setAttr("aref.m", b.getI64IntegerAttr(td.m));
        reluOp->setAttr("aref.n", b.getI64IntegerAttr(td.n));
        GetExitOp::create(b, loc, chAcc[lane], getAcc.getToken(),
                          {AsyncOpKind::RVV});
        PutExitOp::create(b, loc, chD[lane], putD.getToken(),
                          {AsyncOpKind::RVV});
      }
    }
  }

  // Handle `K == 0 && !spec.zero` where `sched.streams` had no `matrix` tasks:
  // emit `@rvm` C -> ACC pass-through per tile so C -> ACC -> (RVV ->) store
  // forms a complete pipeline.
  if (panelCount == 0 && !spec.zero) {
    std::string matEng = cfg.machine.defaultEngineFor("matrix");
    SmallVector<Id> loadCIds;
    for (const auto &[id, td] : taskMeta) {
      if (td.kind == "load_c")
        loadCIds.push_back(id);
    }
    llvm::sort(loadCIds, [&](Id a, Id b) {
      return sched.placements.at(a).sequence < sched.placements.at(b).sequence;
    });
    std::map<int64_t, SmallVector<TaskDescriptor>> matByIss;
    for (Id id : loadCIds) {
      const TaskDescriptor &td = taskMeta.at(id);
      int64_t mIss = owners[td.lane][Matrix];
      matByIss[mIss].push_back(td);
    }
    for (const auto &[mIss, tds] : matByIss) {
      b.setInsertionPointToEnd(pBlock);
      auto withOp = WithOp::create(b, loc, FlatSymbolRefAttr::get(ctx, matEng),
                                   b.getI64IntegerAttr(mIss));
      Block *sBlock = b.createBlock(&withOp.getBody());
      b.setInsertionPointToStart(sBlock);
      for (const TaskDescriptor &td : tds) {
        waitForPriorStore(td);
        auto putAcc = PutEnterOp::create(b, loc, chAcc[td.lane]);
        auto getC = GetEnterOp::create(b, loc, chC[td.lane]);
        Value cView = makeStaticSubview2D(b, loc, getC.getBuffers()[0], 0, 0,
                                          td.rows, td.cols);
        Value accInit = makeStaticSubview2D(b, loc, putAcc.getBuffers()[0], 0,
                                            0, td.rows, td.cols);
        memref::CopyOp::create(b, loc, cView, accInit);
        GetExitOp::create(b, loc, chC[td.lane], getC.getToken(),
                          {AsyncOpKind::RVMMMA});
        PutExitOp::create(b, loc, chAcc[td.lane], putAcc.getToken(),
                          {AsyncOpKind::RVMMMA});
      }
    }
  }

  return success();
}

LogicalResult materializeListScheduledGemm(func::FuncOp fn,
                                           const ExtractedGemm &gemm,
                                           const SchedulerConfig &cfg) {
  int64_t mt = llvm::divideCeil(gemm.spec.m, cfg.tm);
  int64_t nt = llvm::divideCeil(gemm.spec.n, cfg.tn);
  int64_t tileCount = mt * nt;
  if (tileCount * std::max<int64_t>(1, gemm.totalPanels) > 2048)
    return materializeStructuredLongKGemm(fn, gemm, cfg);

  Partition legacy =
      legacyPartition(cfg.machine, std::min(tileCount, cfg.effectiveWindow()));
  bool explore = cfg.autoPartition && cfg.pipeline != "serial" &&
                 llvm::any_of(cfg.machine.resources, [](const auto &entry) {
                   return entry.second.numIssuers > 1;
                 });
  Partition alternative;
  if (failed(emitListSchedule(fn, gemm, cfg, legacy,
                              explore ? &alternative : nullptr)))
    return failure();
  if (!explore || legacy == alternative)
    return success();

  // Ownership can change which broadcasts share a ring. Rebuild the graph
  // and compare the *emitted* streams, including blocking at channel gates.
  // Suppress diagnostics only for a discarded speculative variant.
  OwningOpRef<func::FuncOp> candidate(fn.clone());
  SimulationResult trial;
  {
    ScopedDiagnosticHandler ignore(fn.getContext(), [](Diagnostic &) {});
    if (failed(emitListSchedule(*candidate, gemm, cfg, alternative, nullptr)) ||
        failed(mlir::verify(*candidate)) || failed(verifyARef(*candidate)) ||
        failed(simulateARefProgram(*candidate, trial)))
      return success();
  }
  SimulationResult baseline;
  if (failed(simulateARefProgram(fn, baseline)))
    return failure();
  if (trial.schedule.makespan < baseline.schedule.makespan)
    fn.getBody().takeBody(candidate->getBody());
  return success();
}

struct ConvertPass : PassWrapper<ConvertPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertPass)
  ConvertPass() = default;
  ConvertPass(const ConvertPass &other) : PassWrapper(other) {}

  Option<std::string> pipeline{*this, "pipeline", llvm::cl::init("both"),
                               llvm::cl::desc("serial, intra, inter or both")};
  Option<std::string> order{*this, "order", llvm::cl::init("nm"),
                            llvm::cl::desc("nm, mn or auto traversal")};
  Option<std::string> partition{
      *this, "partition", llvm::cl::init("legacy"),
      llvm::cl::desc("legacy or auto issuer partition")};
  Option<std::string> machineFile{*this, "machine",
                                  llvm::cl::desc("Abstract machine JSON file")};
  Option<int64_t> tm{*this, "tile-m", llvm::cl::init(32)};
  Option<int64_t> tn{*this, "tile-n", llvm::cl::init(32)};
  Option<int64_t> panelK{*this, "panel-k", llvm::cl::init(256)};
  Option<int64_t> depth{*this, "depth", llvm::cl::init(2)};
  Option<int64_t> window{*this, "window", llvm::cl::init(4)};
  Option<bool> reuse{*this, "reuse", llvm::cl::init(true)};

  StringRef getArgument() const final { return "convert-contract-to-aref"; }
  StringRef getDescription() const final {
    return "Schedule verified GEMM Contract v1 into Triton-style ARef streams";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<ARefDialect, affine::AffineDialect, arith::ArithDialect,
                    scf::SCFDialect, memref::MemRefDialect,
                    linalg::LinalgDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (failed(contract::verifyKernelContract(module)))
      return signalPassFailure();
    if (failed(prepareGemmTiles(module, panelK)))
      return signalPassFailure();

    if (pipeline != "serial" && pipeline != "intra" && pipeline != "inter" &&
        pipeline != "both") {
      module.emitError("expected serial, intra, inter or both");
      return signalPassFailure();
    }
    if (order != "nm" && order != "mn" && order != "auto") {
      module.emitError("expected nm, mn or auto traversal");
      return signalPassFailure();
    }
    if (partition != "legacy" && partition != "auto") {
      module.emitError("expected legacy or auto issuer partition");
      return signalPassFailure();
    }
    if (tm <= 0 || tn <= 0 || tm > INT64_MAX / 4 / tn || depth <= 0 ||
        window <= 0) {
      module.emitError("invalid ARef tile size, depth or window");
      return signalPassFailure();
    }

    SchedulerConfig cfg;
    cfg.pipeline = pipeline.getValue();
    cfg.order = order.getValue();
    cfg.tm = tm;
    cfg.tn = tn;
    cfg.panelK = panelK;
    cfg.depth = depth;
    cfg.window = window;
    cfg.reuse = reuse;
    cfg.autoPartition = partition == "auto";
    cfg.machine = defaultMachine();

    if (!machineFile.getValue().empty()) {
      auto file = llvm::MemoryBuffer::getFile(machineFile.getValue());
      if (!file) {
        module.emitError("cannot open ARef machine: ")
            << file.getError().message();
        return signalPassFailure();
      }
      if (failed(parseMachineJson(module, (*file)->getBuffer(), cfg.machine)))
        return signalPassFailure();
    }

    for (auto fn : module.getOps<func::FuncOp>()) {
      if (fn.isExternal())
        continue;
      ExtractedGemm gemm;
      if (failed(extractSyncGemm(fn, gemm)))
        return signalPassFailure();
      SchedulerConfig fnCfg = cfg;
      if (order.getValue() == "auto")
        fnCfg.order = chooseAutoOrder(gemm.spec, fnCfg).str();
      if (!gemm.spec.m || !gemm.spec.n) {
        OpBuilder b(fn.getContext());
        Location loc = fn.getLoc();
        Value argB = fn.getArgument(1);
        auto bArgTy = cast<MemRefType>(argB.getType());
        fn.front().clear();
        b.setInsertionPointToStart(&fn.front());
        if (gemm.spec.nk && bArgTy.getLayout().isIdentity()) {
          (void)memref::TransposeOp::create(
              b, loc, argB,
              AffineMapAttr::get(AffineMap::getPermutationMap(
                  ArrayRef<unsigned>{1, 0}, fn.getContext())));
        }
        auto prog = ProgramOp::create(
            b, loc, machineToAttr(fn.getContext(), fnCfg.machine));
        prog->setAttr("aref.pipeline", b.getStringAttr(fnCfg.pipeline));
        prog->setAttr("aref.order", b.getStringAttr(fnCfg.order));
        prog->setAttr("aref.tile_m", b.getI64IntegerAttr(fnCfg.tm));
        prog->setAttr("aref.tile_n", b.getI64IntegerAttr(fnCfg.tn));
        prog->setAttr("aref.depth", b.getI64IntegerAttr(fnCfg.depth));
        prog->setAttr("aref.window", b.getI64IntegerAttr(fnCfg.window));
        prog->setAttr("aref.reuse", b.getBoolAttr(fnCfg.reuse));
        prog->setAttr("aref.zero", b.getBoolAttr(gemm.spec.zero));
        prog->setAttr("aref.relu", b.getBoolAttr(gemm.spec.relu));
        b.createBlock(&prog.getBody());
        b.setInsertionPointAfter(prog);
        func::ReturnOp::create(b, loc);
        continue;
      }
      if (failed(materializeListScheduledGemm(fn, gemm, fnCfg)))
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
    return "Verify Triton-style ARef channel regions, capabilities and hazards";
  }
  void runOnOperation() override {
    if (failed(verifyARef(getOperation())))
      return signalPassFailure();
  }
};

} // namespace

FailureOr<GemmSpec> analyzeARefProgramGemm(func::FuncOp fn) {
  if (fn.getOps<ProgramOp>().empty())
    return analyzeGemm(fn);
  if (failed(verifyARef(fn)))
    return failure();

  auto semWalk = fn.walk([](Operation *op) -> WalkResult {
    if (auto attr = op->getAttr("contract.compute")) {
      auto compute = dyn_cast<DictionaryAttr>(attr);
      if (!compute || compute.get("order")) {
        op->emitError(
            "reference-ordered matmul requires synchronous scalar execution");
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  if (semWalk.wasInterrupted())
    return failure();

  if (fn.getNumResults() ||
      (fn.getNumArguments() != 3 && fn.getNumArguments() != 4))
    return fn.emitError(
        "expected one static GEMM entry (A, B, C/D) or (A, B, C, D)");
  for (Value arg : fn.getArguments()) {
    auto mr = dyn_cast<MemRefType>(arg.getType());
    if (!mr || mr.getRank() != 2 || !mr.hasStaticShape() || mr.getMemorySpace())
      return fn.emitError("GEMM requires static rank-two memref arguments");
  }

  bool hasTranspose = !fn.getOps<memref::TransposeOp>().empty();
  auto aTy = cast<MemRefType>(fn.getArgument(0).getType());
  auto bTy = cast<MemRefType>(fn.getArgument(1).getType());
  auto outTy = cast<MemRefType>(fn.getArguments().back().getType());
  int64_t M = aTy.getDimSize(0), K = aTy.getDimSize(1);
  int64_t N = bTy.getDimSize(hasTranspose ? 0 : 1);
  if (!aTy.getElementType().isSignlessInteger(8) ||
      !bTy.getElementType().isSignlessInteger(8) ||
      !outTy.getElementType().isSignlessInteger(32) ||
      outTy.getShape() != ArrayRef<int64_t>{M, N})
    return fn.emitError("expected signed i8 A/B and i32 C/D GEMM matrices");

  bool nk = hasTranspose;
  if (!bTy.getLayout().isIdentity()) {
    SmallVector<int64_t> strides;
    int64_t offset = 0;
    if (hasTranspose || failed(bTy.getStridesAndOffset(strides, offset)) ||
        offset != 0 || strides != SmallVector<int64_t>{1, K})
      return fn.emitError("B must be contiguous in N or K with zero offset");
    nk = true;
  }

  // Verify every native Linalg payload inside `aref.program`.
  auto payloadCheck = fn.walk([&](Operation *op) -> WalkResult {
    if (auto dot = dyn_cast<linalg::MatmulOp>(op)) {
      if (!signedDot(dot) || dot.hasUserDefinedMaps()) {
        dot.emitError("expected signed i8 x i8 -> i32 linalg.matmul");
        return WalkResult::interrupt();
      }
    } else if (auto fill = dyn_cast<linalg::FillOp>(op)) {
      if (!zeroFill(fill, fill.getOutputs()[0])) {
        fill.emitError("expected i32 zero fill of accumulator");
        return WalkResult::interrupt();
      }
    } else if (auto gen = dyn_cast<linalg::GenericOp>(op)) {
      if (!signedRelu(gen, Value())) {
        gen.emitError("unsupported GEMM epilogue, expected elementwise maxsi "
                      "with zero");
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  if (payloadCheck.wasInterrupted())
    return failure();

  SimulationResult sim;
  if (failed(simulateARefProgram(fn, sim, nullptr, nullptr,
                                 /*timingIndependentCheck=*/true)))
    return failure();

  const auto &nodes = sim.traceGraph.nodes;
  struct TileProgress {
    bool seeded = false, zeroSeed = false;
    int64_t kCursor = 0;
    int64_t rows = 0, cols = 0;
    bool didRelu = false, stored = false;
  };
  std::map<std::pair<int64_t, int64_t>, TileProgress> tiles;
  std::optional<bool> globalZero;
  std::optional<bool> globalRelu;

  for (const Node &n : nodes) {
    if (n.resource.empty())
      continue;
    auto key = std::make_pair(n.m, n.n);
    if (n.kind == "zero" || n.kind == "load_c") {
      bool isZero = (n.kind == "zero");
      if (isZero && fn.getNumArguments() != 3)
        return fn.emitError("zero-initialized GEMM expects 3 arguments");
      if (globalZero && *globalZero != isZero)
        return fn.emitError(
            "inconsistent accumulator initialization across tiles");
      globalZero = isZero;
      TileProgress &tp = tiles[key];
      if (tp.seeded)
        return fn.emitError("duplicate accumulator seed for GEMM tile");
      tp.seeded = true;
      tp.zeroSeed = isZero;
      tp.rows = n.rows;
      tp.cols = n.cols;
    } else if (n.kind == "matmul") {
      TileProgress &tp = tiles[key];
      if (!tp.seeded || tp.didRelu || tp.stored || n.k != tp.kCursor ||
          n.rows != tp.rows || n.cols != tp.cols)
        return fn.emitError(
            "out-of-order or unseeded GEMM K panel contraction");
      tp.kCursor += n.width;
    } else if (n.kind == "relu") {
      TileProgress &tp = tiles[key];
      if (!tp.seeded || tp.kCursor != K || tp.didRelu || tp.stored)
        return fn.emitError("ReLU must follow complete K accumulation");
      tp.didRelu = true;
    } else if (n.kind == "store") {
      TileProgress &tp = tiles[key];
      if (!tp.seeded || tp.kCursor != K || tp.stored || n.rows != tp.rows ||
          n.cols != tp.cols)
        return fn.emitError("GEMM writeback before complete K accumulation");
      if (globalRelu && *globalRelu != tp.didRelu)
        return fn.emitError("inconsistent ReLU epilogue across GEMM tiles");
      globalRelu = tp.didRelu;
      tp.stored = true;
    } else if (n.kind != "load_a" && n.kind != "load_b") {
      return fn.emitError("unexpected non-GEMM task in ARef program: ")
             << n.kind;
    }
  }

  int64_t coveredElements = 0;
  for (const auto &[coord, tp] : tiles) {
    if (!tp.stored || tp.kCursor != K)
      return fn.emitError("incomplete GEMM output tile or K reduction");
    coveredElements += tp.rows * tp.cols;
  }
  if (coveredElements != M * N)
    return fn.emitError("GEMM tiles do not cover M x N output exactly once");

  ProgramOp prog = *fn.getOps<ProgramOp>().begin();
  bool defaultZero = false, defaultRelu = false;
  if (auto zAttr = prog->getAttrOfType<BoolAttr>("aref.zero"))
    defaultZero = zAttr.getValue();
  if (auto rAttr = prog->getAttrOfType<BoolAttr>("aref.relu"))
    defaultRelu = rAttr.getValue();
  bool isZero = globalZero.value_or(defaultZero);
  bool isRelu = globalRelu.value_or(defaultRelu);
  bool inplace = (fn.getNumArguments() == 3) && !isZero;
  return GemmSpec{M, N, K, nk, isZero, inplace, isRelu};
}

void registerARefPasses() {
  PassRegistration<ConvertPass>();
  PassRegistration<VerifyPass>();
  registerARefLoweringPasses();
  registerARefCombinePass();
  registerARefSoftwarePipelinePass();
  registerARefSimulatorPasses();
}

} // namespace buddy::aref
