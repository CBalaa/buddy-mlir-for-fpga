//===- ConvertContractToARef.cpp - Static scheduler to multi-issuer ARef --===//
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
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include <algorithm>
#include <map>
#include <set>

using namespace mlir;

namespace buddy::aref {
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
  Machine machine;
};

struct PanelSegment {
  bool isLoop = false;
  int64_t kBegin = 0;
  int64_t width = 0;
  int64_t count = 1; // number of panels of size `width`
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

PutEnterOp emitPutEnter(OpBuilder &b, Location loc, Value ref, Value slot,
                        Value generation, Value readers = Value()) {
  auto refTy = cast<buddy::aref::RefType>(ref.getType());
  auto leaseTy = buddy::aref::LeaseType::get(b.getContext(),
                                             buddy::aref::LeaseKind::Write);
  return PutEnterOp::create(b, loc, leaseTy, refTy.getElementType(), ref, slot,
                            generation, readers);
}

ModifyEnterOp emitModifyEnter(OpBuilder &b, Location loc, Value ref, Value slot,
                              Value fromGeneration, Value toGeneration,
                              Value readers = Value()) {
  auto refTy = cast<buddy::aref::RefType>(ref.getType());
  auto leaseTy = buddy::aref::LeaseType::get(b.getContext(),
                                             buddy::aref::LeaseKind::Modify);
  return ModifyEnterOp::create(b, loc, leaseTy, refTy.getElementType(), ref,
                               slot, fromGeneration, toGeneration, readers);
}

GetEnterOp emitGetEnter(OpBuilder &b, Location loc, Value ref, Value slot,
                        Value generation) {
  auto refTy = cast<buddy::aref::RefType>(ref.getType());
  auto leaseTy =
      buddy::aref::LeaseType::get(b.getContext(), buddy::aref::LeaseKind::Read);
  return GetEnterOp::create(b, loc, leaseTy, refTy.getElementType(), ref, slot,
                            generation);
}

void buildSignedMatmulBody(OpBuilder &b, Location loc, Value lhs, Value rhs,
                           Value acc) {
  auto dot =
      linalg::MatmulOp::create(b, loc, ValueRange{lhs, rhs}, ValueRange{acc});
  dot.setCast(linalg::TypeFn::cast_signed);
  // Ensure the region performs signed i8 -> i32 wrapping multiply-accumulate.
  Region &reg = dot.getRegion();
  reg.getBlocks().clear();
  Block *body = b.createBlock(&reg, reg.end(),
                              {b.getI8Type(), b.getI8Type(), b.getI32Type()},
                              {loc, loc, loc});
  Value aExt =
      arith::ExtSIOp::create(b, loc, b.getI32Type(), body->getArgument(0));
  Value bExt =
      arith::ExtSIOp::create(b, loc, b.getI32Type(), body->getArgument(1));
  Value prod = arith::MulIOp::create(b, loc, aExt, bExt);
  Value sum = arith::AddIOp::create(b, loc, body->getArgument(2), prod);
  linalg::YieldOp::create(b, loc, sum);
}

void buildZeroFillBody(OpBuilder &b, Location loc, Value zeroI32, Value acc) {
  linalg::FillOp::create(b, loc, ValueRange{zeroI32}, ValueRange{acc});
}

void buildSignedReluBody(OpBuilder &b, Location loc, Value zeroI32, Value acc) {
  AffineMap idMap = b.getMultiDimIdentityMap(2);
  SmallVector<AffineMap> maps{idMap};
  SmallVector<utils::IteratorType> iters{utils::IteratorType::parallel,
                                         utils::IteratorType::parallel};
  linalg::GenericOp::create(
      b, loc, TypeRange{}, ValueRange{}, ValueRange{acc}, maps, iters,
      [&](OpBuilder &nb, Location nloc, ValueRange args) {
        Value clamped = arith::MaxSIOp::create(nb, nloc, args[0], zeroI32);
        linalg::YieldOp::create(nb, nloc, clamped);
      });
}

// Structured loop materializer for ultra-long K reductions (e.g. K = 131073),
// keeping static IR size O(tiles * segments) instead of O(tiles * panels).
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

  // Clear synchronous body and rebuild with `aref.program`.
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

  Value chA, chB;
  if (spec.k > 0) {
    auto aRefTy = buddy::aref::RefType::get(
        ctx, effDepth, MemRefType::get({maxRows, maxK}, b.getI8Type()));
    auto bRefTy = buddy::aref::RefType::get(
        ctx, effDepth, MemRefType::get({maxK, maxCols}, b.getI8Type()));
    auto ca = CreateOp::create(b, loc, aRefTy);
    ca->setAttr("aref.role", b.getStringAttr("A"));
    chA = ca.getRef();
    auto cb = CreateOp::create(b, loc, bRefTy);
    cb->setAttr("aref.role", b.getStringAttr("B"));
    chB = cb.getRef();
  }
  auto accRefTy = buddy::aref::RefType::get(
      ctx, 1, MemRefType::get({maxRows, maxCols}, b.getI32Type()));
  auto cAcc = CreateOp::create(b, loc, accRefTy);
  cAcc->setAttr("aref.role", b.getStringAttr("ACC"));
  Value chAcc = cAcc.getRef();

  auto dmaOp = WithOp::create(
      b, loc, FlatSymbolRefAttr::get(ctx, cfg.machine.defaultEngineFor("copy")),
      b.getI64IntegerAttr(0));
  Block *dmaBlock = b.createBlock(&dmaOp.getBody());

  b.setInsertionPointToEnd(pBlock);
  auto rvmOp = WithOp::create(
      b, loc,
      FlatSymbolRefAttr::get(ctx, cfg.machine.defaultEngineFor("matrix")),
      b.getI64IntegerAttr(0));
  Block *rvmBlock = b.createBlock(&rvmOp.getBody());

  Block *rvvBlock = nullptr;
  if (spec.relu) {
    b.setInsertionPointToEnd(pBlock);
    auto rvvOp = WithOp::create(
        b, loc,
        FlatSymbolRefAttr::get(ctx, cfg.machine.defaultEngineFor("vector")),
        b.getI64IntegerAttr(0));
    rvvBlock = b.createBlock(&rvvOp.getBody());
  }

  b.setInsertionPointToEnd(pBlock);
  if (chA)
    DestroyOp::create(b, loc, chA);
  if (chB)
    DestroyOp::create(b, loc, chB);
  DestroyOp::create(b, loc, chAcc);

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
  int64_t gensPerAccTile =
      1 + ((!spec.zero && spec.k > 0) ? 1 : 0) + (spec.relu ? 1 : 0);
  auto tokTy = buddy::aref::TokenType::get(ctx);
  int64_t tileCursor = 0;

  for (const AxisSegment &oSeg : outerSegs) {
    for (const AxisSegment &iSeg : innerSegs) {
      const AxisSegment &mSeg = nm ? iSeg : oSeg;
      const AxisSegment &nSeg = nm ? oSeg : iSeg;
      int64_t rows = mSeg.extent;
      int64_t cols = nSeg.extent;
      int64_t quadBaseTile = tileCursor;
      tileCursor += oSeg.count * iSeg.count;

      auto emitInTileLoops = [&](Block *rootBlock, auto bodyBuilder) {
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

        Value mLocal = nm ? iIv : oIv;
        Value nLocal = nm ? oIv : iIv;
        Value mTile =
            arith::AddIOp::create(b, loc, constIdx(b, mSeg.beginTile), mLocal);
        Value nTile =
            arith::AddIOp::create(b, loc, constIdx(b, nSeg.beginTile), nLocal);
        Value r0Val = arith::MulIOp::create(b, loc, mTile, constIdx(b, cfg.tm));
        Value c0Val = arith::MulIOp::create(b, loc, nTile, constIdx(b, cfg.tn));

        Value oScaled =
            arith::MulIOp::create(b, loc, oIv, constIdx(b, iSeg.count));
        Value qOrd = arith::AddIOp::create(b, loc, oScaled, iIv);
        Value tVal =
            arith::AddIOp::create(b, loc, constIdx(b, quadBaseTile), qOrd);

        Value gSeedVal =
            arith::MulIOp::create(b, loc, tVal, constIdx(b, gensPerAccTile));
        Value gDotVal =
            (!spec.zero && spec.k > 0)
                ? arith::AddIOp::create(b, loc, gSeedVal, constIdx(b, 1))
                : gSeedVal;
        Value gFinalVal =
            spec.relu ? arith::AddIOp::create(b, loc, gDotVal, constIdx(b, 1))
                      : gDotVal;
        Value basePanelVal =
            arith::MulIOp::create(b, loc, tVal, constIdx(b, gemm.totalPanels));

        bodyBuilder(setBodyEnd, r0Val, c0Val, gSeedVal, gDotVal, gFinalVal,
                    basePanelVal);
      };

      // 1. DMA stream for quadrant `(mSeg, nSeg)`.
      emitInTileLoops(dmaBlock, [&](auto setBodyEnd, Value r0Val, Value c0Val,
                                    Value gSeedVal, Value /*gDotVal*/,
                                    Value gFinalVal, Value basePanelVal) {
        Value c0Dma = constIdx(b, 0);
        Value depthVal = constIdx(b, effDepth);
        if (!spec.zero) {
          auto enterC = emitPutEnter(b, loc, chAcc, c0Dma, gSeedVal);
          Value srcC =
              makeMixedSubview2D(b, loc, argC, r0Val, c0Val, rows, cols);
          Value dstC =
              makeStaticSubview2D(b, loc, enterC.getBuffer(), 0, 0, rows, cols);
          auto loadC = CopyOp::create(b, loc, tokTy, srcC, dstC,
                                      ValueRange{enterC.getLease()});
          PutExitOp::create(b, loc, enterC.getLease(),
                            ValueRange{loadC.getDone()});
        }

        int64_t localPanelCursor = 0;
        for (const PanelSegment &seg : gemm.segments) {
          Value segBaseGen = arith::AddIOp::create(
              b, loc, basePanelVal, constIdx(b, localPanelCursor));
          if (seg.isLoop && seg.count > 1) {
            Value lb = constIdx(b, 0);
            Value ub = constIdx(b, seg.count);
            Value stepOne = constIdx(b, 1);
            Value widthVal = constIdx(b, seg.width);
            Value kStartVal = constIdx(b, seg.kBegin);

            auto kLoop = scf::ForOp::create(b, loc, lb, ub, stepOne);
            b.setInsertionPointToStart(kLoop.getBody());
            Value pIv = kLoop.getInductionVar();
            Value genVal = arith::AddIOp::create(b, loc, segBaseGen, pIv);
            Value slotVal = arith::RemUIOp::create(b, loc, genVal, depthVal);
            Value kStep = arith::MulIOp::create(b, loc, pIv, widthVal);
            Value kOff = arith::AddIOp::create(b, loc, kStartVal, kStep);

            auto enterA = emitPutEnter(b, loc, chA, slotVal, genVal);
            Value srcA =
                makeMixedSubview2D(b, loc, argA, r0Val, kOff, rows, seg.width);
            Value dstA = makeStaticSubview2D(b, loc, enterA.getBuffer(), 0, 0,
                                             rows, seg.width);
            auto cpA = CopyOp::create(b, loc, tokTy, srcA, dstA,
                                      ValueRange{enterA.getLease()});
            PutExitOp::create(b, loc, enterA.getLease(),
                              ValueRange{cpA.getDone()});

            auto enterB = emitPutEnter(b, loc, chB, slotVal, genVal);
            Value srcB = makeMixedSubview2D(b, loc, logicalB, kOff, c0Val,
                                            seg.width, cols);
            Value dstB = makeStaticSubview2D(b, loc, enterB.getBuffer(), 0, 0,
                                             seg.width, cols);
            auto cpB = CopyOp::create(b, loc, tokTy, srcB, dstB,
                                      ValueRange{enterB.getLease()});
            PutExitOp::create(b, loc, enterB.getLease(),
                              ValueRange{cpB.getDone()});

            setBodyEnd();
          } else {
            for (int64_t j = 0; j < seg.count; ++j) {
              Value genVal =
                  arith::AddIOp::create(b, loc, segBaseGen, constIdx(b, j));
              Value slotVal = arith::RemUIOp::create(b, loc, genVal, depthVal);
              int64_t kOff = seg.kBegin + j * seg.width;

              auto enterA = emitPutEnter(b, loc, chA, slotVal, genVal);
              Value srcA = makeMixedSubview2D(
                  b, loc, argA, r0Val, b.getIndexAttr(kOff), rows, seg.width);
              Value dstA = makeStaticSubview2D(b, loc, enterA.getBuffer(), 0, 0,
                                               rows, seg.width);
              auto cpA = CopyOp::create(b, loc, tokTy, srcA, dstA,
                                        ValueRange{enterA.getLease()});
              PutExitOp::create(b, loc, enterA.getLease(),
                                ValueRange{cpA.getDone()});

              auto enterB = emitPutEnter(b, loc, chB, slotVal, genVal);
              Value srcB =
                  makeMixedSubview2D(b, loc, logicalB, b.getIndexAttr(kOff),
                                     c0Val, seg.width, cols);
              Value dstB = makeStaticSubview2D(b, loc, enterB.getBuffer(), 0, 0,
                                               seg.width, cols);
              auto cpB = CopyOp::create(b, loc, tokTy, srcB, dstB,
                                        ValueRange{enterB.getLease()});
              PutExitOp::create(b, loc, enterB.getLease(),
                                ValueRange{cpB.getDone()});
            }
          }
          localPanelCursor += seg.count;
        }

        auto getD = emitGetEnter(b, loc, chAcc, c0Dma, gFinalVal);
        Value srcD =
            makeStaticSubview2D(b, loc, getD.getBuffer(), 0, 0, rows, cols);
        Value dstD =
            makeMixedSubview2D(b, loc, argOut, r0Val, c0Val, rows, cols);
        auto stD = CopyOp::create(b, loc, tokTy, srcD, dstD,
                                  ValueRange{getD.getLease()});
        GetExitOp::create(b, loc, getD.getLease(), ValueRange{stD.getDone()});
        WaitOp::create(b, loc, ValueRange{stD.getDone()});
      });

      // 2. RVM stream for quadrant `(mSeg, nSeg)`.
      emitInTileLoops(rvmBlock, [&](auto setBodyEnd, Value /*r0Val*/,
                                    Value /*c0Val*/, Value gSeedVal,
                                    Value gDotVal, Value /*gFinalVal*/,
                                    Value basePanelVal) {
        Value c0Rvm = constIdx(b, 0);
        Value depthVal = constIdx(b, effDepth);
        Value accLease, accBuf, prevRvmTok;
        bool isWriteAcc = false;
        if (spec.zero) {
          isWriteAcc = true;
          auto wAcc = emitPutEnter(b, loc, chAcc, c0Rvm, gSeedVal);
          accLease = wAcc.getLease();
          accBuf =
              makeStaticSubview2D(b, loc, wAcc.getBuffer(), 0, 0, rows, cols);
          Value z32 = arith::ConstantIntOp::create(b, loc, 0, 32);
          auto fillExec =
              ExecuteOp::create(b, loc, tokTy, ValueRange{accLease});
          Block *fb = b.createBlock(&fillExec.getBody());
          b.setInsertionPointToStart(fb);
          buildZeroFillBody(b, loc, z32, accBuf);
          setBodyEnd();
          prevRvmTok = fillExec.getDone();
        } else if (spec.k > 0) {
          auto mAcc = emitModifyEnter(b, loc, chAcc, c0Rvm, gSeedVal, gDotVal);
          accLease = mAcc.getLease();
          accBuf =
              makeStaticSubview2D(b, loc, mAcc.getBuffer(), 0, 0, rows, cols);
        }

        int64_t localPanelCursor = 0;
        for (const PanelSegment &seg : gemm.segments) {
          Value segBaseGen = arith::AddIOp::create(
              b, loc, basePanelVal, constIdx(b, localPanelCursor));
          if (seg.isLoop && seg.count > 1) {
            int64_t loopStart = 0;
            if (!prevRvmTok) {
              Value sl0 = arith::RemUIOp::create(b, loc, segBaseGen, depthVal);
              auto ga = emitGetEnter(b, loc, chA, sl0, segBaseGen);
              auto gb = emitGetEnter(b, loc, chB, sl0, segBaseGen);
              Value va = makeStaticSubview2D(b, loc, ga.getBuffer(), 0, 0, rows,
                                             seg.width);
              Value vb = makeStaticSubview2D(b, loc, gb.getBuffer(), 0, 0,
                                             seg.width, cols);
              auto dotExec = ExecuteOp::create(
                  b, loc, tokTy,
                  ValueRange{ga.getLease(), gb.getLease(), accLease});
              Block *db = b.createBlock(&dotExec.getBody());
              b.setInsertionPointToStart(db);
              buildSignedMatmulBody(b, loc, va, vb, accBuf);
              setBodyEnd();
              GetExitOp::create(b, loc, ga.getLease(),
                                ValueRange{dotExec.getDone()});
              GetExitOp::create(b, loc, gb.getLease(),
                                ValueRange{dotExec.getDone()});
              prevRvmTok = dotExec.getDone();
              loopStart = 1;
            }
            if (loopStart < seg.count) {
              Value lb = constIdx(b, loopStart);
              Value ub = constIdx(b, seg.count);
              Value stepOne = constIdx(b, 1);
              auto kLoop = scf::ForOp::create(b, loc, lb, ub, stepOne,
                                              ValueRange{prevRvmTok});
              b.setInsertionPointToStart(kLoop.getBody());
              Value pIv = kLoop.getInductionVar();
              Value carried = kLoop.getRegionIterArg(0);
              Value genVal = arith::AddIOp::create(b, loc, segBaseGen, pIv);
              Value slotVal = arith::RemUIOp::create(b, loc, genVal, depthVal);

              auto ga = emitGetEnter(b, loc, chA, slotVal, genVal);
              auto gb = emitGetEnter(b, loc, chB, slotVal, genVal);
              Value va = makeStaticSubview2D(b, loc, ga.getBuffer(), 0, 0, rows,
                                             seg.width);
              Value vb = makeStaticSubview2D(b, loc, gb.getBuffer(), 0, 0,
                                             seg.width, cols);
              auto dotExec = ExecuteOp::create(
                  b, loc, tokTy,
                  ValueRange{ga.getLease(), gb.getLease(), accLease, carried});
              Block *db = b.createBlock(&dotExec.getBody());
              b.setInsertionPointToStart(db);
              buildSignedMatmulBody(b, loc, va, vb, accBuf);
              b.setInsertionPointAfter(dotExec);
              GetExitOp::create(b, loc, ga.getLease(),
                                ValueRange{dotExec.getDone()});
              GetExitOp::create(b, loc, gb.getLease(),
                                ValueRange{dotExec.getDone()});
              scf::YieldOp::create(b, loc, ValueRange{dotExec.getDone()});
              setBodyEnd();
              prevRvmTok = kLoop.getResult(0);
            }
          } else {
            for (int64_t j = 0; j < seg.count; ++j) {
              Value genVal =
                  arith::AddIOp::create(b, loc, segBaseGen, constIdx(b, j));
              Value slotVal = arith::RemUIOp::create(b, loc, genVal, depthVal);
              auto ga = emitGetEnter(b, loc, chA, slotVal, genVal);
              auto gb = emitGetEnter(b, loc, chB, slotVal, genVal);
              Value va = makeStaticSubview2D(b, loc, ga.getBuffer(), 0, 0, rows,
                                             seg.width);
              Value vb = makeStaticSubview2D(b, loc, gb.getBuffer(), 0, 0,
                                             seg.width, cols);
              SmallVector<Value> deps{ga.getLease(), gb.getLease(), accLease};
              if (prevRvmTok)
                deps.push_back(prevRvmTok);
              auto dotExec = ExecuteOp::create(b, loc, tokTy, deps);
              Block *db = b.createBlock(&dotExec.getBody());
              b.setInsertionPointToStart(db);
              buildSignedMatmulBody(b, loc, va, vb, accBuf);
              setBodyEnd();
              GetExitOp::create(b, loc, ga.getLease(),
                                ValueRange{dotExec.getDone()});
              GetExitOp::create(b, loc, gb.getLease(),
                                ValueRange{dotExec.getDone()});
              prevRvmTok = dotExec.getDone();
            }
          }
          localPanelCursor += seg.count;
        }

        if (accLease) {
          if (isWriteAcc)
            PutExitOp::create(b, loc, accLease, ValueRange{prevRvmTok});
          else
            ModifyExitOp::create(b, loc, accLease, ValueRange{prevRvmTok});
        }
      });

      // 3. Optional RVV ReLU stream for quadrant `(mSeg, nSeg)`.
      if (spec.relu) {
        emitInTileLoops(rvvBlock, [&](auto setBodyEnd, Value /*r0Val*/,
                                      Value /*c0Val*/, Value /*gSeedVal*/,
                                      Value gDotVal, Value gFinalVal,
                                      Value /*basePanelVal*/) {
          Value c0Rvv = constIdx(b, 0);
          auto mRelu =
              emitModifyEnter(b, loc, chAcc, c0Rvv, gDotVal, gFinalVal);
          Value vBuf =
              makeStaticSubview2D(b, loc, mRelu.getBuffer(), 0, 0, rows, cols);
          Value z32 = arith::ConstantIntOp::create(b, loc, 0, 32);
          auto reluExec =
              ExecuteOp::create(b, loc, tokTy, ValueRange{mRelu.getLease()});
          Block *rb = b.createBlock(&reluExec.getBody());
          b.setInsertionPointToStart(rb);
          buildSignedReluBody(b, loc, z32, vBuf);
          setBodyEnd();
          ModifyExitOp::create(b, loc, mRelu.getLease(),
                               ValueRange{reluExec.getDone()});
        });
      }
    }
  }
  return success();
}

// Full static list-scheduled multi-issuer GEMM lowering.
LogicalResult materializeListScheduledGemm(func::FuncOp fn,
                                           const ExtractedGemm &gemm,
                                           const SchedulerConfig &cfg) {
  const GemmSpec &spec = gemm.spec;
  MLIRContext *ctx = fn.getContext();

  bool nm = cfg.order == "nm";
  int64_t mt = llvm::divideCeil(spec.m, cfg.tm);
  int64_t nt = llvm::divideCeil(spec.n, cfg.tn);
  int64_t tileCount = mt * nt;
  int64_t inner = nm ? mt : nt;

  // Expand concrete panel widths & offsets.
  struct PanelSpec {
    int64_t ordinal = 0;
    int64_t kOffset = 0;
    int64_t width = 0;
  };
  SmallVector<PanelSpec> panels;
  for (const PanelSegment &seg : gemm.segments) {
    for (int64_t j = 0; j < seg.count; ++j) {
      panels.push_back({static_cast<int64_t>(panels.size()),
                        seg.kBegin + j * seg.width, seg.width});
    }
  }
  int64_t panelCount = static_cast<int64_t>(panels.size());

  // For ultra-long K reductions (e.g. K = 131073 -> 513 panels), emit compact
  // structured `scf.for` K loops instead of unrolling thousands of panel ops.
  if (tileCount * std::max<int64_t>(1, panelCount) > 2048)
    return materializeStructuredLongKGemm(fn, gemm, cfg);

  int64_t effWindow = (cfg.pipeline == "serial" || cfg.pipeline == "intra")
                          ? 1
                          : std::min(cfg.window, tileCount);
  int64_t effDepth = (cfg.pipeline == "serial" || cfg.pipeline == "inter" ||
                      gemm.sharedScratch)
                         ? 1
                         : cfg.depth;
  int64_t numLanes = std::max<int64_t>(1, effWindow);

  // Build internal C++ task + 4-state buffer Graph for `scheduleGraphStatic`.
  Graph graph;
  graph.tileCount = tileCount;
  graph.panelCount = panelCount;

  struct TaskDescriptor {
    std::string kind; // load_a, load_b, load_c, zero, matmul, relu, store
    int64_t tile = -1;
    int64_t m = 0, n = 0, rows = 0, cols = 0;
    int64_t panel = -1, k = 0, width = 0;
    int64_t aSlot = -1, aGen = -1, aReaders = 1;
    int64_t bSlot = -1, bGen = -1, bReaders = 1;
    int64_t accSlot = -1, accFromGen = -1, accGen = -1;
    bool isFirstDotOfTile = false;
    bool isLastDotOfTile = false;
  };
  DenseMap<Id, TaskDescriptor> taskMeta;

  struct SimSlotPlan {
    int64_t nextGen = 0;
    Id lastPublish = -1;
    std::vector<Id> lastReleases;
  };
  std::vector<SimSlotPlan> aSlots(numLanes * effDepth);
  std::vector<SimSlotPlan> bSlots(numLanes * effDepth);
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

  for (int64_t base = 0; base < tileCount;) {
    int64_t groupLanes = std::min(numLanes, tileCount - base);
    if (cfg.reuse && inner > 1)
      groupLanes = std::min(groupLanes, inner - (base % inner));

    bool shareB = cfg.reuse && inner > 1 && groupLanes > 1 && nm;
    bool shareA = cfg.reuse && inner > 1 && groupLanes > 1 && !nm;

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
      td.m = ti.m;
      td.n = ti.n;
      td.rows = ti.rows;
      td.cols = ti.cols;
      td.accSlot = ti.accSlot;
      td.accGen = g0;
      td.isLastDotOfTile = (spec.zero && panelCount == 0);
      taskMeta[seedId] = td;

      ti.accCurGen = g0;
      ti.prevAccHwNode = seedId;

      // When !spec.zero (load_c on @dma), publish ACC immediately after load_c
      // so @rvm can `modify.enter` it. When spec.zero and panelCount > 0, @rvm
      // keeps the write lease across its matmul panels and publishes at the
      // end.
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
    for (int64_t pIdx = 0; pIdx < panelCount; ++pIdx) {
      const PanelSpec &ps = panels[pIdx];

      SmallVector<Id> pubANodes(groupLanes, -1), loadANodes(groupLanes, -1);
      SmallVector<int64_t> panelASlot(groupLanes, -1),
          panelAGen(groupLanes, -1);

      if (shareA) {
        const TileInfo &first = group.front();
        int64_t sl = first.lane * effDepth + (pIdx % effDepth);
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
        Id ldId = addNode(std::move(ld));

        TaskDescriptor td;
        td.kind = "load_a";
        td.tile = first.t;
        td.m = first.m;
        td.n = first.n;
        td.rows = first.rows;
        td.panel = pIdx;
        td.k = ps.kOffset;
        td.width = ps.width;
        td.aSlot = sl;
        td.aGen = gen;
        td.aReaders = groupLanes;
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
        }
      } else {
        for (int64_t l = 0; l < groupLanes; ++l) {
          const TileInfo &ti = group[l];
          int64_t sl = ti.lane * effDepth + (pIdx % effDepth);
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
          Id ldId = addNode(std::move(ld));

          TaskDescriptor td;
          td.kind = "load_a";
          td.tile = ti.t;
          td.m = ti.m;
          td.n = ti.n;
          td.rows = ti.rows;
          td.panel = pIdx;
          td.k = ps.kOffset;
          td.width = ps.width;
          td.aSlot = sl;
          td.aGen = gen;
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
        }
      }

      SmallVector<Id> pubBNodes(groupLanes, -1), loadBNodes(groupLanes, -1);
      SmallVector<int64_t> panelBSlot(groupLanes, -1),
          panelBGen(groupLanes, -1);

      if (shareB) {
        const TileInfo &first = group.front();
        int64_t sl = first.lane * effDepth + (pIdx % effDepth);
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
        Id ldId = addNode(std::move(ld));

        TaskDescriptor td;
        td.kind = "load_b";
        td.tile = first.t;
        td.m = first.m;
        td.n = first.n;
        td.cols = first.cols;
        td.panel = pIdx;
        td.k = ps.kOffset;
        td.width = ps.width;
        td.bSlot = sl;
        td.bGen = gen;
        td.bReaders = groupLanes;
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
        }
      } else {
        for (int64_t l = 0; l < groupLanes; ++l) {
          const TileInfo &ti = group[l];
          int64_t sl = ti.lane * effDepth + (pIdx % effDepth);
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
          Id ldId = addNode(std::move(ld));

          TaskDescriptor td;
          td.kind = "load_b";
          td.tile = ti.t;
          td.m = ti.m;
          td.n = ti.n;
          td.cols = ti.cols;
          td.panel = pIdx;
          td.k = ps.kOffset;
          td.width = ps.width;
          td.bSlot = sl;
          td.bGen = gen;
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
        }
      }

      // Matmul contractions for each tile in `group`.
      for (int64_t l = 0; l < groupLanes; ++l) {
        TileInfo &ti = group[l];
        SimSlotPlan &accSp = accSlots[ti.accSlot];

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

        TaskDescriptor td;
        td.kind = "matmul";
        td.tile = ti.t;
        td.m = ti.m;
        td.n = ti.n;
        td.rows = ti.rows;
        td.cols = ti.cols;
        td.panel = pIdx;
        td.k = ps.kOffset;
        td.width = ps.width;
        td.aSlot = panelASlot[l];
        td.aGen = panelAGen[l];
        td.bSlot = panelBSlot[l];
        td.bGen = panelBGen[l];
        td.accSlot = ti.accSlot;
        td.accFromGen = fromAccGen;
        td.accGen = ti.accCurGen;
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
        td.m = ti.m;
        td.n = ti.n;
        td.rows = ti.rows;
        td.cols = ti.cols;
        td.accSlot = ti.accSlot;
        td.accFromGen = fromGen;
        td.accGen = reluGen;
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
      td.m = ti.m;
      td.n = ti.n;
      td.rows = ti.rows;
      td.cols = ti.cols;
      td.accSlot = ti.accSlot;
      td.accGen = ti.accCurGen;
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

  // Run the strict in-order static list scheduler!
  Schedule sched;
  if (std::string err = scheduleGraphStatic(graph, cfg.machine, sched);
      !err.empty())
    return fn.emitError("cannot statically schedule ARef program: ") << err;

  // Ensure all matrix tasks belonging to the same output tile run on the same
  // matrix issuer `tile % matrix.numIssuers` so one live write/modify lease on
  // `%ch_acc[slot]` covers all K panels of that tile cleanly!
  int64_t numMatIssuers = cfg.machine.resources.count("matrix")
                              ? cfg.machine.resources.at("matrix").numIssuers
                              : 1;
  if (numMatIssuers > 1) {
    std::vector<Id> allMat;
    for (int64_t iss = 0; iss < numMatIssuers; ++iss) {
      auto it = sched.streams.find({"matrix", iss});
      if (it != sched.streams.end()) {
        llvm::append_range(allMat, it->second);
        sched.streams.erase(it);
      }
    }
    llvm::sort(allMat, [&](Id a, Id b) {
      return sched.placements[a].sequence < sched.placements[b].sequence;
    });
    for (Id id : allMat) {
      int64_t targetIss = taskMeta[id].tile % numMatIssuers;
      sched.streams[{"matrix", targetIss}].push_back(id);
    }
  }

  // When multiple copy issuers exist, partition each rolling-window lane across
  // dedicated copy issuers (`load_c` on `lane*3`, `store` + private inputs on
  // `lane*3+1`, shared multi-reader inputs on `lane*3+2`) so `load_c`, `load_a`
  // and `load_b` dispatch concurrently while private inputs of tile `t` await
  // `store(t - numLanes)` on their lane's store issuer.
  int64_t numCopyIssuers = cfg.machine.resources.count("copy")
                               ? cfg.machine.resources.at("copy").numIssuers
                               : 1;
  if (numCopyIssuers > 1) {
    std::vector<Id> allCopy;
    for (int64_t iss = 0; iss < numCopyIssuers; ++iss) {
      auto it = sched.streams.find({"copy", iss});
      if (it != sched.streams.end()) {
        llvm::append_range(allCopy, it->second);
        sched.streams.erase(it);
      }
    }
    llvm::sort(allCopy, [&](Id a, Id b) {
      return sched.placements[a].sequence < sched.placements[b].sequence;
    });
    for (Id id : allCopy) {
      const TaskDescriptor &td = taskMeta[id];
      int64_t lane = td.tile % numLanes;
      int64_t sub = 1;
      if (td.kind == "load_c")
        sub = 0;
      else if ((td.kind == "load_a" && td.aReaders > 1) ||
               (td.kind == "load_b" && td.bReaders > 1))
        sub = 2;
      int64_t targetIss = (lane * 3 + sub) % numCopyIssuers;
      sched.streams[{"copy", targetIss}].push_back(id);
    }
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

  Value chA, chB;
  if (spec.k > 0) {
    auto aRefTy = buddy::aref::RefType::get(
        ctx, numLanes * effDepth,
        MemRefType::get({maxRows, maxK}, b.getI8Type()));
    auto bRefTy = buddy::aref::RefType::get(
        ctx, numLanes * effDepth,
        MemRefType::get({maxK, maxCols}, b.getI8Type()));
    auto ca = CreateOp::create(b, loc, aRefTy);
    ca->setAttr("aref.role", b.getStringAttr("A"));
    chA = ca.getRef();
    auto cb = CreateOp::create(b, loc, bRefTy);
    cb->setAttr("aref.role", b.getStringAttr("B"));
    chB = cb.getRef();
  }
  auto accRefTy = buddy::aref::RefType::get(
      ctx, numLanes, MemRefType::get({maxRows, maxCols}, b.getI32Type()));
  auto cAcc = CreateOp::create(b, loc, accRefTy);
  cAcc->setAttr("aref.role", b.getStringAttr("ACC"));
  Value chAcc = cAcc.getRef();

  // Emit each non-empty `(resource, issuer)` stream as an `aref.with` block.
  for (const auto &[streamKey, taskIds] : sched.streams) {
    if (taskIds.empty())
      continue;
    const auto &[resName, issIdx] = streamKey;
    std::string engName = cfg.machine.defaultEngineFor(resName);
    b.setInsertionPointToEnd(pBlock);
    auto withOp = WithOp::create(b, loc, FlatSymbolRefAttr::get(ctx, engName),
                                 b.getI64IntegerAttr(issIdx));
    Block *sBlock = b.createBlock(&withOp.getBody());
    b.setInsertionPointToStart(sBlock);

    DenseMap<int64_t, Value> idxCache;
    auto idxVal = [&](int64_t v) -> Value {
      auto it = idxCache.find(v);
      if (it != idxCache.end())
        return it->second;
      OpBuilder::InsertionGuard g(b);
      b.setInsertionPointToStart(sBlock);
      Value c = arith::ConstantIndexOp::create(b, loc, v);
      idxCache[v] = c;
      return c;
    };
    Value zeroI32;
    auto getZeroI32 = [&]() -> Value {
      if (!zeroI32) {
        OpBuilder::InsertionGuard g(b);
        b.setInsertionPointToStart(sBlock);
        zeroI32 = arith::ConstantIntOp::create(b, loc, 0, 32);
      }
      return zeroI32;
    };

    // Per-tile live accumulator state on matrix stream.
    struct LiveAcc {
      Value lease;
      Value buffer;
      Value lastTok;
      bool isWrite = false;
    };
    DenseMap<int64_t, LiveAcc> liveMatAcc;
    SmallVector<Value> unawaitedStores;
    DenseMap<int64_t, Value> tileStoreToken;
    DenseSet<Value> awaitedStoreSet;

    for (Id tid : taskIds) {
      const TaskDescriptor &td = taskMeta[tid];
      int64_t r0 = td.m * cfg.tm, c0 = td.n * cfg.tn;

      // In single-tile-window modes (serial / intra) or zero-init cross-tile
      // wraparound on the same DMA stream, ensure tile `t - numLanes`'s store
      // has retired before issuing tile `t`'s loads on `@dma`.
      if (resName == "copy" && td.tile >= numLanes &&
          (effWindow == 1 || spec.zero || numCopyIssuers > 1) &&
          (td.kind == "load_c" || td.kind == "load_a" || td.kind == "load_b")) {
        auto stIt = tileStoreToken.find(td.tile - numLanes);
        if (stIt != tileStoreToken.end() &&
            awaitedStoreSet.insert(stIt->second).second) {
          WaitOp::create(b, loc, ValueRange{stIt->second});
          llvm::erase(unawaitedStores, stIt->second);
        }
      }

      auto tokTy = buddy::aref::TokenType::get(ctx);
      if (td.kind == "load_c") {
        auto enter =
            emitPutEnter(b, loc, chAcc, idxVal(td.accSlot), idxVal(td.accGen));
        Value src = makeStaticSubview2D(b, loc, argC, r0, c0, td.rows, td.cols);
        Value dst = makeStaticSubview2D(b, loc, enter.getBuffer(), 0, 0,
                                        td.rows, td.cols);
        auto cp = CopyOp::create(b, loc, tokTy, src, dst,
                                 ValueRange{enter.getLease()});
        PutExitOp::create(b, loc, enter.getLease(), ValueRange{cp.getDone()});
      } else if (td.kind == "load_a") {
        Value rdrs = td.aReaders > 1 ? idxVal(td.aReaders) : Value();
        auto enter =
            emitPutEnter(b, loc, chA, idxVal(td.aSlot), idxVal(td.aGen), rdrs);
        Value src =
            makeStaticSubview2D(b, loc, argA, r0, td.k, td.rows, td.width);
        Value dst = makeStaticSubview2D(b, loc, enter.getBuffer(), 0, 0,
                                        td.rows, td.width);
        auto cp = CopyOp::create(b, loc, tokTy, src, dst,
                                 ValueRange{enter.getLease()});
        cp->setAttr("aref.panel", b.getI64IntegerAttr(td.panel));
        cp->setAttr("aref.n", b.getI64IntegerAttr(td.n));
        PutExitOp::create(b, loc, enter.getLease(), ValueRange{cp.getDone()});
      } else if (td.kind == "load_b") {
        Value rdrs = td.bReaders > 1 ? idxVal(td.bReaders) : Value();
        auto enter =
            emitPutEnter(b, loc, chB, idxVal(td.bSlot), idxVal(td.bGen), rdrs);
        Value src =
            makeStaticSubview2D(b, loc, logicalB, td.k, c0, td.width, td.cols);
        Value dst = makeStaticSubview2D(b, loc, enter.getBuffer(), 0, 0,
                                        td.width, td.cols);
        auto cp = CopyOp::create(b, loc, tokTy, src, dst,
                                 ValueRange{enter.getLease()});
        cp->setAttr("aref.panel", b.getI64IntegerAttr(td.panel));
        cp->setAttr("aref.m", b.getI64IntegerAttr(td.m));
        PutExitOp::create(b, loc, enter.getLease(), ValueRange{cp.getDone()});
      } else if (td.kind == "store") {
        auto enter =
            emitGetEnter(b, loc, chAcc, idxVal(td.accSlot), idxVal(td.accGen));
        Value src = makeStaticSubview2D(b, loc, enter.getBuffer(), 0, 0,
                                        td.rows, td.cols);
        Value dst =
            makeStaticSubview2D(b, loc, argOut, r0, c0, td.rows, td.cols);
        auto cp = CopyOp::create(b, loc, tokTy, src, dst,
                                 ValueRange{enter.getLease()});
        GetExitOp::create(b, loc, enter.getLease(), ValueRange{cp.getDone()});
        tileStoreToken[td.tile] = cp.getDone();
        unawaitedStores.push_back(cp.getDone());
      } else if (td.kind == "zero") {
        auto enter =
            emitPutEnter(b, loc, chAcc, idxVal(td.accSlot), idxVal(td.accGen));
        Value accView = makeStaticSubview2D(b, loc, enter.getBuffer(), 0, 0,
                                            td.rows, td.cols);
        auto ex =
            ExecuteOp::create(b, loc, tokTy, ValueRange{enter.getLease()});
        ex->setAttr("aref.m", b.getI64IntegerAttr(td.m));
        ex->setAttr("aref.n", b.getI64IntegerAttr(td.n));
        Block *eb = b.createBlock(&ex.getBody());
        b.setInsertionPointToStart(eb);
        buildZeroFillBody(b, loc, getZeroI32(), accView);
        b.setInsertionPointAfter(ex);
        if (td.isLastDotOfTile) {
          PutExitOp::create(b, loc, enter.getLease(), ValueRange{ex.getDone()});
        } else {
          liveMatAcc[td.tile] =
              LiveAcc{enter.getLease(), accView, ex.getDone(), true};
        }
      } else if (td.kind == "matmul") {
        auto ga = emitGetEnter(b, loc, chA, idxVal(td.aSlot), idxVal(td.aGen));
        auto gb = emitGetEnter(b, loc, chB, idxVal(td.bSlot), idxVal(td.bGen));
        Value va = makeStaticSubview2D(b, loc, ga.getBuffer(), 0, 0, td.rows,
                                       td.width);
        Value vb = makeStaticSubview2D(b, loc, gb.getBuffer(), 0, 0, td.width,
                                       td.cols);
        if (td.isFirstDotOfTile && !liveMatAcc.count(td.tile)) {
          auto mod = emitModifyEnter(b, loc, chAcc, idxVal(td.accSlot),
                                     idxVal(td.accFromGen), idxVal(td.accGen));
          Value accView = makeStaticSubview2D(b, loc, mod.getBuffer(), 0, 0,
                                              td.rows, td.cols);
          liveMatAcc[td.tile] =
              LiveAcc{mod.getLease(), accView, Value(), false};
        }
        LiveAcc &la = liveMatAcc[td.tile];
        SmallVector<Value> deps{ga.getLease(), gb.getLease(), la.lease};
        if (la.lastTok)
          deps.push_back(la.lastTok);
        auto ex = ExecuteOp::create(b, loc, tokTy, deps);
        ex->setAttr("aref.panel", b.getI64IntegerAttr(td.panel));
        ex->setAttr("aref.m", b.getI64IntegerAttr(td.m));
        ex->setAttr("aref.n", b.getI64IntegerAttr(td.n));
        Block *eb = b.createBlock(&ex.getBody());
        b.setInsertionPointToStart(eb);
        buildSignedMatmulBody(b, loc, va, vb, la.buffer);
        b.setInsertionPointAfter(ex);
        GetExitOp::create(b, loc, ga.getLease(), ValueRange{ex.getDone()});
        GetExitOp::create(b, loc, gb.getLease(), ValueRange{ex.getDone()});
        la.lastTok = ex.getDone();
        if (td.isLastDotOfTile) {
          if (la.isWrite)
            PutExitOp::create(b, loc, la.lease, ValueRange{la.lastTok});
          else
            ModifyExitOp::create(b, loc, la.lease, ValueRange{la.lastTok});
          liveMatAcc.erase(td.tile);
        }
      } else if (td.kind == "relu") {
        auto mod = emitModifyEnter(b, loc, chAcc, idxVal(td.accSlot),
                                   idxVal(td.accFromGen), idxVal(td.accGen));
        Value accView = makeStaticSubview2D(b, loc, mod.getBuffer(), 0, 0,
                                            td.rows, td.cols);
        auto ex = ExecuteOp::create(b, loc, tokTy, ValueRange{mod.getLease()});
        ex->setAttr("aref.m", b.getI64IntegerAttr(td.m));
        ex->setAttr("aref.n", b.getI64IntegerAttr(td.n));
        Block *eb = b.createBlock(&ex.getBody());
        b.setInsertionPointToStart(eb);
        buildSignedReluBody(b, loc, getZeroI32(), accView);
        b.setInsertionPointAfter(ex);
        ModifyExitOp::create(b, loc, mod.getLease(), ValueRange{ex.getDone()});
      }
    }

    if (!unawaitedStores.empty())
      WaitOp::create(b, loc, unawaitedStores);
  }

  b.setInsertionPointToEnd(pBlock);
  if (chA)
    DestroyOp::create(b, loc, chA);
  if (chB)
    DestroyOp::create(b, loc, chB);
  DestroyOp::create(b, loc, chAcc);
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
    return "Statically schedule verified GEMM Contract v1 into multi-issuer "
           "in-order ARef";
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
    return "Verify multi-issuer ARef versions, leases, completions and exit "
           "state";
  }
  void runOnOperation() override {
    if (failed(verifyARef(getOperation())))
      return signalPassFailure();
  }
};

} // namespace

// Reconstruct and verify full GEMM semantics directly from a multi-issuer
// `aref.program` (used by BDL Mapper & Plan Verifier).
FailureOr<GemmSpec> analyzeARefProgramGemm(func::FuncOp fn) {
  if (fn.getOps<ProgramOp>().empty())
    return analyzeGemm(fn);
  if (failed(verifyARef(fn)))
    return failure();

  // Check Contract attributes & entry argument ABI.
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

  // Verify every Linalg payload inside `aref.execute`.
  auto payloadCheck = fn.walk([&](ExecuteOp ex) -> WalkResult {
    for (Operation &inner : ex.getBody().front()) {
      if (auto dot = dyn_cast<linalg::MatmulOp>(inner)) {
        if (!signedDot(dot) || dot.hasUserDefinedMaps()) {
          dot.emitError("expected signed i8 x i8 -> i32 linalg.matmul");
          return WalkResult::interrupt();
        }
      } else if (auto fill = dyn_cast<linalg::FillOp>(inner)) {
        if (!zeroFill(fill, fill.getOutputs()[0])) {
          fill.emitError("expected i32 zero fill of accumulator");
          return WalkResult::interrupt();
        }
      } else if (auto gen = dyn_cast<linalg::GenericOp>(inner)) {
        if (!signedRelu(gen, Value())) {
          gen.emitError("unsupported GEMM epilogue, expected elementwise maxsi "
                        "with zero");
          return WalkResult::interrupt();
        }
      }
    }
    return WalkResult::advance();
  });
  if (payloadCheck.wasInterrupted())
    return failure();

  // Execute timing-independent simulation to verify exact M x N x K coverage,
  // K accumulation order, initialization uniformity, and output writeback.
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
  registerARefSimulatorPasses();
}

} // namespace buddy::aref
