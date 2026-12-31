//===- ARefLower.cpp - Triton-style AssignStagePhase and LowerAref --------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "ARef/ARef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace buddy::aref {
namespace {

struct StagePhase {
  Value stage;
  Value phase;
};

template <typename EnterOp>
bool regionHasUnassignedEnter(Region &region, Value ref) {
  bool found = false;
  region.walk([&](EnterOp op) {
    if (op.getRef() == ref && !op.getStage()) {
      found = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return found;
}

template <typename EnterOp, typename ExitOp> class StreamStageAssigner {
  Value ref;
  int64_t depth;
  DenseMap<Value, Value> tokenStage;

  StagePhase advance(OpBuilder &b, Location loc, StagePhase cur) {
    Value c0 = arith::ConstantIndexOp::create(b, loc, 0);
    Value c1 = arith::ConstantIndexOp::create(b, loc, 1);
    if (depth == 1) {
      Value nextPhase = arith::XOrIOp::create(b, loc, cur.phase, c1);
      return {c0, nextPhase};
    }
    Value cDepth = arith::ConstantIndexOp::create(b, loc, depth);
    Value cand = arith::AddIOp::create(b, loc, cur.stage, c1);
    Value wrap =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, cand, cDepth);
    Value nextStage = arith::SelectOp::create(b, loc, wrap, c0, cand);
    Value flipped = arith::XOrIOp::create(b, loc, cur.phase, c1);
    Value nextPhase = arith::SelectOp::create(b, loc, wrap, flipped, cur.phase);
    return {nextStage, nextPhase};
  }

  LogicalResult assignForOp(scf::ForOp forOp, StagePhase &state) {
    if (!regionHasUnassignedEnter<EnterOp>(forOp.getRegion(), ref)) {
      // Stage/phase do not advance inside this loop; propagate any outer token
      // stages directly across iter_args.
      unsigned numInit = forOp.getInitArgs().size();
      for (unsigned i = 0; i < numInit; ++i) {
        auto it = tokenStage.find(forOp.getInitArgs()[i]);
        if (it != tokenStage.end())
          tokenStage[forOp.getRegionIterArg(i)] = it->second;
      }
      if (failed(assignBlock(*forOp.getBody(), state)))
        return failure();
      auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
      for (unsigned i = 0; i < numInit; ++i) {
        auto it = tokenStage.find(yieldOp.getOperand(i));
        if (it != tokenStage.end())
          tokenStage[forOp.getResult(i)] = it->second;
      }
      return success();
    }

    OpBuilder b(forOp);
    Location loc = forOp.getLoc();
    SmallVector<Value> newInits(forOp.getInitArgs().begin(),
                                forOp.getInitArgs().end());
    unsigned origCount = newInits.size();

    SmallVector<std::pair<unsigned, unsigned>> carriedTokenPos;
    for (unsigned i = 0; i < origCount; ++i) {
      auto it = tokenStage.find(newInits[i]);
      if (it != tokenStage.end()) {
        unsigned stagePos = newInits.size();
        newInits.push_back(it->second);
        carriedTokenPos.emplace_back(i, stagePos);
      }
    }
    unsigned stageArgPos = newInits.size();
    newInits.push_back(state.stage);
    unsigned phaseArgPos = newInits.size();
    newInits.push_back(state.phase);

    auto newFor =
        scf::ForOp::create(b, loc, forOp.getLowerBound(), forOp.getUpperBound(),
                           forOp.getStep(), newInits);
    newFor->setAttrs(forOp->getAttrs());

    Block *oldBody = forOp.getBody();
    Block *newBody = newFor.getBody();
    // Erase default empty terminator if created by builder.
    if (!newBody->empty())
      newBody->back().erase();

    SmallVector<Value> argReplacements;
    argReplacements.push_back(newFor.getInductionVar());
    for (unsigned i = 0; i < origCount; ++i)
      argReplacements.push_back(newFor.getRegionIterArg(i));
    newBody->getOperations().splice(newBody->begin(), oldBody->getOperations());
    for (auto [oldArg, newArg] :
         llvm::zip(oldBody->getArguments(), argReplacements))
      oldArg.replaceAllUsesWith(newArg);

    for (auto [tokIdx, stgIdx] : carriedTokenPos)
      tokenStage[newFor.getRegionIterArg(tokIdx)] =
          newFor.getRegionIterArg(stgIdx);

    StagePhase bodyState{newFor.getRegionIterArg(stageArgPos),
                         newFor.getRegionIterArg(phaseArgPos)};
    if (failed(assignBlock(*newBody, bodyState)))
      return failure();

    auto yieldOp = cast<scf::YieldOp>(newBody->getTerminator());
    SmallVector<Value> newYields(yieldOp.getOperands().begin(),
                                 yieldOp.getOperands().end());
    for (auto [tokIdx, _] : carriedTokenPos) {
      Value yieldedTok = yieldOp.getOperand(tokIdx);
      auto it = tokenStage.find(yieldedTok);
      if (it == tokenStage.end())
        return yieldOp.emitError("missing stage for loop-carried ARef token");
      newYields.push_back(it->second);
    }
    newYields.push_back(bodyState.stage);
    newYields.push_back(bodyState.phase);
    b.setInsertionPoint(yieldOp);
    scf::YieldOp::create(b, yieldOp.getLoc(), newYields);
    yieldOp.erase();

    for (unsigned i = 0; i < origCount; ++i)
      forOp.getResult(i).replaceAllUsesWith(newFor.getResult(i));
    for (auto [tokIdx, stgIdx] : carriedTokenPos)
      tokenStage[newFor.getResult(tokIdx)] = newFor.getResult(stgIdx);

    state = {newFor.getResult(stageArgPos), newFor.getResult(phaseArgPos)};
    forOp.erase();
    return success();
  }

  LogicalResult assignIfOp(scf::IfOp ifOp, StagePhase &state) {
    bool inThen = regionHasUnassignedEnter<EnterOp>(ifOp.getThenRegion(), ref);
    bool inElse = !ifOp.getElseRegion().empty() &&
                  regionHasUnassignedEnter<EnterOp>(ifOp.getElseRegion(), ref);
    if (!inThen && !inElse) {
      if (failed(assignBlock(*ifOp.thenBlock(), state)))
        return failure();
      if (!ifOp.getElseRegion().empty()) {
        StagePhase elseCopy = state;
        if (failed(assignBlock(*ifOp.elseBlock(), elseCopy)))
          return failure();
      }
      auto thenYield = ifOp.thenYield();
      for (unsigned i = 0, e = ifOp.getNumResults(); i < e; ++i) {
        auto it = tokenStage.find(thenYield.getOperand(i));
        if (it != tokenStage.end())
          tokenStage[ifOp.getResult(i)] = it->second;
      }
      return success();
    }

    OpBuilder b(ifOp);
    Location loc = ifOp.getLoc();
    unsigned origCount = ifOp.getNumResults();
    SmallVector<Type> resTypes(ifOp.getResultTypes().begin(),
                               ifOp.getResultTypes().end());

    SmallVector<unsigned> tokenResultIndices;
    for (unsigned i = 0; i < origCount; ++i) {
      if (isa<buddy::aref::TokenType>(resTypes[i])) {
        auto thenVal = ifOp.thenYield().getOperand(i);
        bool matchesRef = tokenStage.count(thenVal) > 0;
        if (!matchesRef) {
          for (Operation *u : ifOp.getResult(i).getUsers()) {
            if (auto buf = dyn_cast<BufferOp>(u); buf && buf.getRef() == ref)
              matchesRef = true;
            if (auto ex = dyn_cast<ExitOp>(u); ex && ex.getRef() == ref)
              matchesRef = true;
          }
        }
        if (matchesRef) {
          tokenResultIndices.push_back(i);
          resTypes.push_back(b.getIndexType());
        }
      }
    }
    unsigned stageResPos = resTypes.size();
    resTypes.push_back(b.getIndexType());
    unsigned phaseResPos = resTypes.size();
    resTypes.push_back(b.getIndexType());

    auto newIf = scf::IfOp::create(b, loc, resTypes, ifOp.getCondition(),
                                   /*withElseRegion=*/true);
    newIf->setAttrs(ifOp->getAttrs());

    auto spliceBranch = [&](Block *dst, Block *src) {
      if (!dst->empty())
        dst->back().erase();
      if (src) {
        dst->getOperations().splice(dst->begin(), src->getOperations());
      } else {
        OpBuilder eb = OpBuilder::atBlockBegin(dst);
        scf::YieldOp::create(eb, loc);
      }
    };
    spliceBranch(newIf.thenBlock(), ifOp.thenBlock());
    spliceBranch(newIf.elseBlock(),
                 ifOp.getElseRegion().empty() ? nullptr : ifOp.elseBlock());

    StagePhase thenState = state;
    StagePhase elseState = state;
    if (failed(assignBlock(*newIf.thenBlock(), thenState)) ||
        failed(assignBlock(*newIf.elseBlock(), elseState)))
      return failure();

    auto updateBranchYield = [&](scf::YieldOp y, StagePhase brState) {
      SmallVector<Value> operands(y.getOperands().begin(),
                                  y.getOperands().end());
      for (unsigned tokIdx : tokenResultIndices) {
        Value tok = y.getOperand(tokIdx);
        auto it = tokenStage.find(tok);
        operands.push_back(it != tokenStage.end() ? it->second : brState.stage);
      }
      operands.push_back(brState.stage);
      operands.push_back(brState.phase);
      OpBuilder yb(y);
      scf::YieldOp::create(yb, y.getLoc(), operands);
      y.erase();
    };
    updateBranchYield(newIf.thenYield(), thenState);
    updateBranchYield(newIf.elseYield(), elseState);

    for (unsigned i = 0; i < origCount; ++i)
      ifOp.getResult(i).replaceAllUsesWith(newIf.getResult(i));
    for (auto [pos, tokIdx] : llvm::enumerate(tokenResultIndices))
      tokenStage[newIf.getResult(tokIdx)] = newIf.getResult(origCount + pos);

    state = {newIf.getResult(stageResPos), newIf.getResult(phaseResPos)};
    ifOp.erase();
    return success();
  }

  LogicalResult assignBlock(Block &block, StagePhase &state) {
    for (Operation &op : llvm::make_early_inc_range(block)) {
      if (auto enter = dyn_cast<EnterOp>(&op)) {
        if (enter.getRef() != ref)
          continue;
        if (enter.getStage()) {
          state = {enter.getStage(), enter.getPhase()};
          tokenStage[enter.getToken()] = enter.getStage();
          continue;
        }
        OpBuilder b(enter);
        state = advance(b, enter.getLoc(), state);
        enter.getStageMutable().assign(state.stage);
        enter.getPhaseMutable().assign(state.phase);
        tokenStage[enter.getToken()] = state.stage;
      } else if (auto forOp = dyn_cast<scf::ForOp>(&op)) {
        if (failed(assignForOp(forOp, state)))
          return failure();
      } else if (auto ifOp = dyn_cast<scf::IfOp>(&op)) {
        if (failed(assignIfOp(ifOp, state)))
          return failure();
      }
    }
    return success();
  }

public:
  StreamStageAssigner(Value ref, int64_t depth) : ref(ref), depth(depth) {}

  LogicalResult run(WithOp stream, int64_t initPhaseVal) {
    bool hasAnyEnter = false;
    stream.walk([&](EnterOp op) {
      if (op.getRef() == ref)
        hasAnyEnter = true;
    });
    if (!hasAnyEnter)
      return success();

    Block &body = stream.getBody().front();
    StagePhase state{};
    if (regionHasUnassignedEnter<EnterOp>(stream.getBody(), ref)) {
      OpBuilder b = OpBuilder::atBlockBegin(&body);
      Location loc = stream.getLoc();
      state.stage = arith::ConstantIndexOp::create(b, loc, depth - 1);
      state.phase = arith::ConstantIndexOp::create(b, loc, initPhaseVal);
    }
    if (failed(assignBlock(body, state)))
      return failure();

    WalkResult prop = stream.walk([&](Operation *op) -> WalkResult {
      if (auto buf = dyn_cast<BufferOp>(op)) {
        if (buf.getRef() == ref && !buf.getStage()) {
          auto it = tokenStage.find(buf.getToken());
          if (it != tokenStage.end())
            buf.getStageMutable().assign(it->second);
        }
      } else if (auto exit = dyn_cast<ExitOp>(op)) {
        if (exit.getRef() == ref && !exit.getStage()) {
          auto it = tokenStage.find(exit.getToken());
          if (it == tokenStage.end()) {
            exit.emitOpError("unmatched ARef token during stage assignment");
            return WalkResult::interrupt();
          }
          exit.getStageMutable().assign(it->second);
        }
      }
      return WalkResult::advance();
    });
    return failure(prop.wasInterrupted());
  }
};

void updateViewUsersLayout(Value replacedView) {
  SmallVector<memref::SubViewOp> subviews;
  for (Operation *user : replacedView.getUsers()) {
    if (auto sv = dyn_cast<memref::SubViewOp>(user))
      subviews.push_back(sv);
  }
  for (memref::SubViewOp sv : subviews) {
    auto srcTy = cast<MemRefType>(sv.getSource().getType());
    SmallVector<OpFoldResult> offs = sv.getMixedOffsets();
    SmallVector<OpFoldResult> sizes = sv.getMixedSizes();
    SmallVector<OpFoldResult> strides = sv.getMixedStrides();
    MemRefType oldResTy = sv.getType();
    MemRefType inferred =
        oldResTy.getRank() < srcTy.getRank()
            ? memref::SubViewOp::inferRankReducedResultType(
                  oldResTy.getShape(), srcTy, offs, sizes, strides)
            : cast<MemRefType>(memref::SubViewOp::inferResultType(
                  srcTy, offs, sizes, strides));
    if (inferred == oldResTy)
      continue;
    OpBuilder b(sv);
    auto newSv = memref::SubViewOp::create(
        b, sv.getLoc(), inferred, sv.getSource(), offs, sizes, strides);
    newSv->setAttrs(sv->getAttrs());
    sv.getResult().replaceAllUsesWith(newSv.getResult());
    sv.erase();
    updateViewUsersLayout(newSv.getResult());
  }
}

SmallVector<Value> extractStageSlotViews(OpBuilder &b, Location loc,
                                         CreateOp createOp, Value stage) {
  SmallVector<Value> views;
  auto refTy = createOp.getRef().getType();
  for (auto [idx, backing] : llvm::enumerate(createOp.getBuffers())) {
    auto backingTy = cast<MemRefType>(backing.getType());
    MemRefType slotTy = refTy.getSlotType(idx);
    SmallVector<OpFoldResult> offsets, sizes, strides;
    offsets.push_back(stage);
    sizes.push_back(b.getIndexAttr(1));
    strides.push_back(b.getIndexAttr(1));
    for (int64_t dim : slotTy.getShape()) {
      offsets.push_back(b.getIndexAttr(0));
      sizes.push_back(b.getIndexAttr(dim));
      strides.push_back(b.getIndexAttr(1));
    }
    MemRefType viewTy = memref::SubViewOp::inferRankReducedResultType(
        slotTy.getShape(), backingTy, offsets, sizes, strides);
    Value sub = memref::SubViewOp::create(b, loc, viewTy, backing, offsets,
                                          sizes, strides);
    views.push_back(sub);
  }
  return views;
}

void stripDeadTokenControlFlow(ProgramOp program) {
  // Strip dead !aref.token iter_args on scf.for and results on scf.if from
  // innermost to outermost after ARef ops have been erased.
  SmallVector<scf::IfOp> ifOps;
  program.walk([&](scf::IfOp op) { ifOps.push_back(op); });
  for (scf::IfOp ifOp : ifOps) {
    bool hasTok = llvm::any_of(ifOp.getResultTypes(),
                               llvm::IsaPred<buddy::aref::TokenType>);
    if (!hasTok)
      continue;
    SmallVector<unsigned> keep;
    SmallVector<Type> keepTypes;
    for (unsigned i = 0, e = ifOp.getNumResults(); i < e; ++i) {
      if (!isa<buddy::aref::TokenType>(ifOp.getResult(i).getType())) {
        keep.push_back(i);
        keepTypes.push_back(ifOp.getResult(i).getType());
      } else if (!ifOp.getResult(i).use_empty()) {
        keep.clear();
        break;
      }
    }
    if (keep.size() == ifOp.getNumResults())
      continue;
    OpBuilder b(ifOp);
    bool hasElse = !ifOp.getElseRegion().empty();
    auto newIf =
        scf::IfOp::create(b, ifOp.getLoc(), keepTypes, ifOp.getCondition(),
                          hasElse || !keepTypes.empty());
    newIf->setAttrs(ifOp->getAttrs());
    auto moveBranch = [&](Block *dst, Block *src) {
      if (!dst->empty())
        dst->back().erase();
      dst->getOperations().splice(dst->begin(), src->getOperations());
      auto y = cast<scf::YieldOp>(dst->getTerminator());
      SmallVector<Value> newOps;
      for (unsigned idx : keep)
        newOps.push_back(y.getOperand(idx));
      OpBuilder yb(y);
      scf::YieldOp::create(yb, y.getLoc(), newOps);
      y.erase();
    };
    moveBranch(newIf.thenBlock(), ifOp.thenBlock());
    if (hasElse)
      moveBranch(newIf.elseBlock(), ifOp.elseBlock());
    for (auto [newPos, oldIdx] : llvm::enumerate(keep))
      ifOp.getResult(oldIdx).replaceAllUsesWith(newIf.getResult(newPos));
    ifOp.erase();
  }

  SmallVector<scf::ForOp> forOps;
  program.walk([&](scf::ForOp op) { forOps.push_back(op); });
  for (scf::ForOp forOp : forOps) {
    bool hasTok = llvm::any_of(forOp.getResultTypes(),
                               llvm::IsaPred<buddy::aref::TokenType>);
    if (!hasTok)
      continue;
    auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
    SmallVector<unsigned> keep;
    SmallVector<Value> keepInits;
    bool canStrip = true;
    for (unsigned i = 0, e = forOp.getInitArgs().size(); i < e; ++i) {
      if (!isa<buddy::aref::TokenType>(forOp.getInitArgs()[i].getType())) {
        keep.push_back(i);
        keepInits.push_back(forOp.getInitArgs()[i]);
      } else {
        Value regArg = forOp.getRegionIterArg(i);
        bool onlyYieldUses = llvm::all_of(regArg.getUsers(), [&](Operation *u) {
          return u == yieldOp.getOperation();
        });
        if (!forOp.getResult(i).use_empty() || !onlyYieldUses) {
          canStrip = false;
          break;
        }
      }
    }
    if (!canStrip)
      continue;
    OpBuilder b(forOp);
    auto newFor =
        scf::ForOp::create(b, forOp.getLoc(), forOp.getLowerBound(),
                           forOp.getUpperBound(), forOp.getStep(), keepInits);
    newFor->setAttrs(forOp->getAttrs());
    Block *oldBody = forOp.getBody();
    Block *newBody = newFor.getBody();
    if (!newBody->empty())
      newBody->back().erase();
    newBody->getOperations().splice(newBody->begin(), oldBody->getOperations());
    oldBody->getArgument(0).replaceAllUsesWith(newFor.getInductionVar());
    for (auto [newPos, oldIdx] : llvm::enumerate(keep))
      oldBody->getArgument(1 + oldIdx)
          .replaceAllUsesWith(newFor.getRegionIterArg(newPos));
    SmallVector<Value> keepYields;
    for (unsigned idx : keep)
      keepYields.push_back(yieldOp.getOperand(idx));
    OpBuilder yb(yieldOp);
    scf::YieldOp::create(yb, yieldOp.getLoc(), keepYields);
    yieldOp.erase();
    for (auto [newPos, oldIdx] : llvm::enumerate(keep))
      forOp.getResult(oldIdx).replaceAllUsesWith(newFor.getResult(newPos));
    forOp.erase();
  }
}

struct AssignStagePhasePass
    : PassWrapper<AssignStagePhasePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AssignStagePhasePass)
  StringRef getArgument() const final { return "aref-assign-stage-phase"; }
  StringRef getDescription() const final {
    return "Assign cyclic stage and parity phase operands to ARef operations";
  }
  void runOnOperation() override {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (!fn.isExternal() && failed(assignARefStagePhase(fn)))
        return signalPassFailure();
    }
  }
};

struct LowerARefPass : PassWrapper<LowerARefPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerARefPass)
  StringRef getArgument() const final { return "aref-lower"; }
  StringRef getDescription() const final {
    return "Lower Triton-style ARef channels into Empty/Full ring barriers";
  }
  void runOnOperation() override {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (!fn.isExternal() && failed(lowerARefToBarriers(fn)))
        return signalPassFailure();
    }
  }
};

} // namespace

LogicalResult assignARefStagePhase(func::FuncOp function) {
  for (ProgramOp program : function.getOps<ProgramOp>()) {
    SmallVector<CreateOp> creates;
    for (CreateOp create : program.getOps<CreateOp>())
      creates.push_back(create);
    for (CreateOp create : creates) {
      int64_t depth = create.getRef().getType().getDepth();
      for (WithOp stream : program.getOps<WithOp>()) {
        StreamStageAssigner<PutEnterOp, PutExitOp> putAssigner(create.getRef(),
                                                               depth);
        if (failed(putAssigner.run(stream, /*initPhaseVal=*/0)))
          return failure();
        StreamStageAssigner<GetEnterOp, GetExitOp> getAssigner(create.getRef(),
                                                               depth);
        if (failed(getAssigner.run(stream, /*initPhaseVal=*/1)))
          return failure();
      }
    }
  }
  return success();
}

LogicalResult lowerARefToBarriers(func::FuncOp function) {
  if (function.getOps<ProgramOp>().empty())
    return success();

  // Check the per-stream arrival counts before selecting one exit per
  // stream. Once the token users are erased this invariant is no longer
  // available to --aref-verify.
  if (failed(verifyARef(function)) || failed(assignARefStagePhase(function)))
    return failure();

  for (ProgramOp program : function.getOps<ProgramOp>()) {
    SmallVector<CreateOp> creates;
    for (CreateOp create : program.getOps<CreateOp>())
      creates.push_back(create);

    for (CreateOp create : creates) {
      Value ref = create.getRef();
      int64_t depth = create.getRef().getType().getDepth();

      // Count distinct producer and consumer streams and their arrival counts
      // (directly matching Triton NVWS LowerAref::getArrivalCount).
      llvm::SetVector<Operation *> producerStreams, consumerStreams;
      int64_t producerCount = 0;
      int64_t consumerCount = 0;
      for (Operation *user : ref.getUsers()) {
        WithOp stream = user->getParentOfType<WithOp>();
        if (!stream)
          continue;
        if (auto putExit = dyn_cast<PutExitOp>(user)) {
          if (producerStreams.insert(stream.getOperation()))
            producerCount += putExit.getAsyncOps().size();
        } else if (auto getExit = dyn_cast<GetExitOp>(user)) {
          if (consumerStreams.insert(stream.getOperation()))
            consumerCount += getExit.getAsyncOps().size();
        }
      }
      if (producerCount == 0)
        producerCount = 1;
      if (consumerCount == 0)
        consumerCount = 1;

      OpBuilder b(create);
      Location loc = create.getLoc();
      auto barTy = BarrierType::get(b.getContext(), depth);
      auto emptyBar = InitBarrierOp::create(b, loc, barTy, consumerCount);
      emptyBar->setAttr("aref.barrier_role", b.getStringAttr("empty"));
      auto fullBar = InitBarrierOp::create(b, loc, barTy, producerCount);
      fullBar->setAttr("aref.barrier_role", b.getStringAttr("full"));
      if (auto role = create->getAttr("aref.role")) {
        emptyBar->setAttr("aref.role", role);
        fullBar->setAttr("aref.role", role);
      }

      // Completion sequences are separate from Empty parity. A slow observer
      // can therefore wait for an older generation after the slot was reused.
      Value storeCompletion;
      if (llvm::any_of(ref.getUsers(),
                       [](Operation *op) { return isa<WaitStoreOp>(op); })) {
        auto completion = InitBarrierOp::create(b, loc, barTy, 1);
        completion->setAttr("aref.barrier_role",
                            b.getStringAttr("store_completion"));
        completion->setAttr("aref.initial_sequence", b.getI64IntegerAttr(-1));
        storeCompletion = completion;
      }

      SmallVector<Operation *> users(ref.getUsers().begin(),
                                     ref.getUsers().end());
      for (Operation *user : users) {
        OpBuilder ub(user);
        Location uLoc = user->getLoc();
        if (auto putEnter = dyn_cast<PutEnterOp>(user)) {
          if (!putEnter.getStage() || !putEnter.getPhase())
            return putEnter.emitOpError("missing stage or phase before lower");
          WaitBarrierOp::create(ub, uLoc, emptyBar, putEnter.getStage(),
                                putEnter.getPhase());
          SmallVector<Value> views =
              extractStageSlotViews(ub, uLoc, create, putEnter.getStage());
          for (auto [oldBuf, view] : llvm::zip(putEnter.getBuffers(), views)) {
            oldBuf.replaceAllUsesWith(view);
            updateViewUsersLayout(view);
          }
        } else if (auto putExit = dyn_cast<PutExitOp>(user)) {
          if (!putExit.getStage())
            return putExit.emitOpError("missing stage before lower");
          ArriveBarrierOp::create(ub, uLoc, fullBar, putExit.getStage(),
                                  putExit.getAsyncOps());
        } else if (auto getEnter = dyn_cast<GetEnterOp>(user)) {
          if (!getEnter.getStage() || !getEnter.getPhase())
            return getEnter.emitOpError("missing stage or phase before lower");
          WaitBarrierOp::create(ub, uLoc, fullBar, getEnter.getStage(),
                                getEnter.getPhase());
          SmallVector<Value> views =
              extractStageSlotViews(ub, uLoc, create, getEnter.getStage());
          for (auto [oldBuf, view] : llvm::zip(getEnter.getBuffers(), views)) {
            oldBuf.replaceAllUsesWith(view);
            updateViewUsersLayout(view);
          }
        } else if (auto getExit = dyn_cast<GetExitOp>(user)) {
          if (!getExit.getStage())
            return getExit.emitOpError("missing stage before lower");
          ArriveBarrierOp::create(ub, uLoc, emptyBar, getExit.getStage(),
                                  getExit.getAsyncOps());
          if (storeCompletion)
            ArriveStoreBarrierOp::create(ub, uLoc, storeCompletion,
                                         getExit.getStage(),
                                         getExit.getAsyncOps());
        } else if (auto wait = dyn_cast<WaitStoreOp>(user)) {
          Value size = arith::ConstantIndexOp::create(ub, uLoc, depth);
          Value stage =
              arith::RemUIOp::create(ub, uLoc, wait.getGeneration(), size);
          Value sequence =
              arith::DivUIOp::create(ub, uLoc, wait.getGeneration(), size);
          WaitStoreBarrierOp::create(ub, uLoc, storeCompletion, stage,
                                     sequence);
        } else if (auto bufOp = dyn_cast<BufferOp>(user)) {
          if (!bufOp.getStage())
            return bufOp.emitOpError("missing stage before lower");
          SmallVector<Value> views =
              extractStageSlotViews(ub, uLoc, create, bufOp.getStage());
          for (auto [oldBuf, view] : llvm::zip(bufOp.getBuffers(), views)) {
            oldBuf.replaceAllUsesWith(view);
            updateViewUsersLayout(view);
          }
        }
      }

      // Erase exits and buffer ops first, then enter ops, then create.
      for (Operation *user : users)
        if (isa<PutExitOp, GetExitOp, BufferOp, WaitStoreOp>(user))
          user->erase();
      // Strip any dead !aref.token loop iter_args / if results before erasing
      // the defining enter ops.
      stripDeadTokenControlFlow(program);
      for (Operation *user : users)
        if (isa<PutEnterOp, GetEnterOp>(user))
          user->erase();
      create.erase();
    }
  }
  return success();
}

void registerARefLoweringPasses() {
  PassRegistration<AssignStagePhasePass>();
  PassRegistration<LowerARefPass>();
}

} // namespace buddy::aref
