//===- ARefVerify.cpp - Static and protocol verifier for Triton-style ARef
//-===//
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

Value peelViewRoot(Value value) {
  while (true) {
    if (auto view = value.getDefiningOp<ViewLikeOpInterface>())
      value = view.getViewSource();
    else if (auto tr = value.getDefiningOp<memref::TransposeOp>())
      value = tr.getIn();
    else
      break;
  }
  return value;
}

enum class BorrowMode { Put, Get };

struct ActiveToken {
  Value ref;
  BorrowMode mode;
  bool touched = false;
  Value stage;
  Operation *lastPayload = nullptr;
  unsigned payloadCount = 0;
  bool straightLine = true;
};

class StreamVerifier {
  WithOp stream;
  std::string resource;
  const DenseSet<Value> &channelBackingBuffers;
  const DenseSet<Value> &loweredProgramBuffers;

  DenseMap<Value, ActiveToken> activeTokens;
  DenseMap<Value, size_t> putArrivals, getArrivals;
  DenseSet<Value> retiredTokens;
  DenseMap<Value, Value> slotBufferToToken;
  DenseSet<Value> knownSlotBuffers;
  DenseSet<Value> validatedStoreWaitRefs;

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
    if (auto rem = dyn_cast<arith::RemSIOp>(op)) {
      if (getConstantIntValue(rem.getRhs()) == 0)
        return op->emitError("remainder by zero constant in ARef stream");
    }
    return success();
  }

  LogicalResult checkAsyncOpCompatibility(Operation *op, ArrayAttr asyncOps,
                                          std::optional<BorrowMode> mode) {
    bool storer = stream.getEngine() == "storer";
    for (AsyncOpKind kind : parseAsyncOpArrayAttr(asyncOps)) {
      switch (kind) {
      case AsyncOpKind::None:
        break;
      case AsyncOpKind::DMALoad:
        if (mode && *mode != BorrowMode::Put)
          return op->emitOpError("#aref.async_op<dma_load> requires put.exit");
        if (resource != "copy" || storer)
          return op->emitOpError(
              "#aref.async_op<dma_load> requires a loader stream");
        break;
      case AsyncOpKind::DMAStore:
        if (mode && *mode != BorrowMode::Get)
          return op->emitOpError("#aref.async_op<dma_store> requires get.exit");
        if (!storer)
          return op->emitOpError(
              "#aref.async_op<dma_store> requires @storer. Regenerate the "
              "ARef IR or split writeback into a dedicated @storer stream");
        break;
      case AsyncOpKind::RVMMMA:
        if (resource != "matrix")
          return op->emitOpError(
                     "#aref.async_op<rvm_mma> requires a matrix stream, got '")
                 << resource << "'";
        break;
      case AsyncOpKind::RVV:
        if (resource != "vector")
          return op->emitOpError(
                     "#aref.async_op<rvv> requires a vector stream, got '")
                 << resource << "'";
        break;
      }
    }
    return success();
  }

  LogicalResult checkBufferAccess(Operation *op, Value memrefVal,
                                  bool isWrite) {
    Value root = peelViewRoot(memrefVal);
    if (channelBackingBuffers.contains(root))
      return op->emitOpError(
          "direct access to ARef backing storage outside enter/exit");

    if (knownSlotBuffers.contains(root)) {
      auto tokIt = slotBufferToToken.find(root);
      if (tokIt == slotBufferToToken.end())
        return op->emitOpError("tile access without a live ARef region");
      Value tok = tokIt->second;
      if (retiredTokens.contains(tok))
        return op->emitOpError("tile access uses an exited ARef region");
      auto actIt = activeTokens.find(tok);
      if (actIt == activeTokens.end())
        return op->emitOpError("tile access without a live ARef region");
      ActiveToken &act = actIt->second;
      if (act.mode == BorrowMode::Get && isWrite)
        return op->emitOpError("read region cannot overwrite its ARef tile");
      act.touched = true;
      // A single MMA can consume several buffers from one token. Count it
      // once, while keeping distinct DMA copies as separate completions.
      if (act.lastPayload != op) {
        act.lastPayload = op;
        ++act.payloadCount;
        act.straightLine &= tok.getParentBlock() == op->getBlock();
      }
      return success();
    }

    if (loweredProgramBuffers.contains(root) || isa<BlockArgument>(root) ||
        root.getDefiningOp<memref::AllocaOp>())
      return success();

    return op->emitOpError("unexpected unmanaged memory root in ARef stream");
  }

  LogicalResult verifyCopy(memref::CopyOp copy) {
    Value srcRoot = peelViewRoot(copy.getSource());
    Value dstRoot = peelViewRoot(copy.getTarget());
    bool srcSlot = knownSlotBuffers.contains(srcRoot) ||
                   loweredProgramBuffers.contains(srcRoot);
    bool dstSlot = knownSlotBuffers.contains(dstRoot) ||
                   loweredProgramBuffers.contains(dstRoot);
    bool internalSeed = srcSlot && dstSlot;
    if (resource != "copy" && !(resource == "matrix" && internalSeed))
      return copy.emitOpError(
                 "memref.copy requires a copy-capable stream, got '")
             << resource << "'";
    auto srcTy = cast<MemRefType>(copy.getSource().getType());
    auto dstTy = cast<MemRefType>(copy.getTarget().getType());
    if (srcTy.getElementType() != dstTy.getElementType() ||
        srcTy.getShape() != dstTy.getShape())
      return copy.emitOpError(
          "expects matching source and destination tile shapes");
    if (failed(checkBufferAccess(copy, copy.getSource(), /*isWrite=*/false)) ||
        failed(checkBufferAccess(copy, copy.getTarget(), /*isWrite=*/true)))
      return failure();

    // A function argument (possibly viewed or transposed) is external memory.
    // Check the payload itself, including after lowering has erased the tokens.
    if (resource == "copy") {
      if (stream.getEngine() == "storer") {
        if (isa<BlockArgument>(srcRoot) || !isa<BlockArgument>(dstRoot))
          return copy.emitOpError("@storer only supports SPM-to-DDR copies");
      } else if (isa<BlockArgument>(dstRoot)) {
        return copy.emitOpError(
            "DMA writeback to DDR requires @storer. Regenerate the ARef IR "
            "or split writeback into a dedicated @storer stream");
      }
    }
    return success();
  }

  LogicalResult verifyWaitStore(WaitStoreOp wait) {
    if (resource != "matrix" &&
        (resource != "copy" || stream.getEngine() == "storer"))
      return wait.emitOpError("requires a loader or matrix stream");
    auto create = wait.getRef().getDefiningOp<CreateOp>();
    if (!create || create->getParentOp() != stream->getParentOp())
      return wait.emitOpError(
          "requires a channel declared in the same aref.program");
    if (validatedStoreWaitRefs.contains(wait.getRef()))
      return success();

    // Observing completed writeback neither borrows a tile nor adds an arrival
    // to the Empty barrier. Its sole consumer must be the final DMA writer.
    WithOp consumer;
    bool hasStoreExit = false;
    for (Operation *user : wait.getRef().getUsers()) {
      if (!isa<GetEnterOp, GetExitOp>(user))
        continue;
      auto owner = user->getParentOfType<WithOp>();
      if (!owner || owner.getEngine() != "storer" ||
          (consumer && consumer != owner))
        return wait.emitOpError(
            "requires a final output channel with one @storer consumer");
      consumer = owner;
      if (auto exit = dyn_cast<GetExitOp>(user)) {
        if (exit.getAsyncOps().empty() ||
            llvm::any_of(
                parseAsyncOpArrayAttr(exit.getAsyncOps()),
                [](AsyncOpKind kind) { return kind != AsyncOpKind::DMAStore; }))
          return wait.emitOpError(
              "requires a @storer consumer with dma_store completion");
        hasStoreExit = true;
      }
    }
    if (!hasStoreExit)
      return wait.emitOpError(
          "requires a final output channel with one @storer consumer");
    validatedStoreWaitRefs.insert(wait.getRef());
    return success();
  }

  LogicalResult verifyLinalg(linalg::LinalgOp linalgOp) {
    Operation *op = linalgOp.getOperation();
    if (op->getNumResults() || !linalgOp.hasPureBufferSemantics())
      return op->emitOpError(
          "expects bufferized Linalg operations without SSA results");
    if (resource == "copy")
      return op->emitOpError("Linalg compute cannot run on a copy stream");
    if (isa<linalg::MatmulOp>(op) && resource != "matrix")
      return op->emitOpError(
          "matrix contraction requires a matrix-capable stream");
    if (isa<linalg::GenericOp>(op) && resource != "vector")
      return op->emitOpError(
          "elementwise generic requires a vector-capable stream");

    WalkResult inner = op->walk([&](Operation *nested) {
      for (Type ty : nested->getOperandTypes())
        if (isa<RefType, buddy::aref::TokenType, BarrierType>(ty))
          return WalkResult::interrupt();
      for (Type ty : nested->getResultTypes())
        if (isa<RefType, buddy::aref::TokenType, BarrierType>(ty))
          return WalkResult::interrupt();
      if (nested == op || isa<linalg::YieldOp>(nested))
        return WalkResult::advance();
      if (!isMemoryEffectFree(nested) ||
          llvm::any_of(nested->getOperandTypes(),
                       llvm::IsaPred<BaseMemRefType>))
        return WalkResult::interrupt();
      return WalkResult::advance();
    });
    if (inner.wasInterrupted())
      return op->emitOpError(
          "unexpected side effect or captured ARef handle in Linalg body");

    for (Value in : linalgOp.getDpsInputs())
      if (isa<BaseMemRefType>(in.getType()))
        if (failed(checkBufferAccess(op, in, /*isWrite=*/false)))
          return failure();
    for (Value out : linalgOp.getDpsInits())
      if (isa<BaseMemRefType>(out.getType()))
        if (failed(checkBufferAccess(op, out, /*isWrite=*/true)))
          return failure();
    return success();
  }

  LogicalResult openRegion(Operation *op, Value ref, Value tok,
                           ValueRange buffers, BorrowMode mode, Value stage) {
    int64_t numStages = cast<RefType>(ref.getType()).getDepth();
    int64_t sameRefCount = 0;
    for (const auto &[activeTok, info] : activeTokens) {
      if (info.ref != ref)
        continue;
      if (info.mode != mode || (stage && info.stage == stage))
        return op->emitOpError(
            "overlapping ARef enter regions on the same channel in one stream");
      ++sameRefCount;
    }
    if (sameRefCount >= numStages)
      return op->emitOpError(
          "overlapping ARef enter regions on the same channel in one stream");
    activeTokens[tok] = ActiveToken{ref, mode, /*touched=*/false, stage};
    for (Value buf : buffers) {
      knownSlotBuffers.insert(buf);
      slotBufferToToken[buf] = tok;
    }
    return success();
  }

  LogicalResult closeRegion(Operation *op, Value ref, Value tok,
                            ArrayAttr asyncOps, BorrowMode expectedMode,
                            Value stage) {
    if (retiredTokens.contains(tok))
      return op->emitOpError("ARef token exited more than once");
    auto it = activeTokens.find(tok);
    if (it == activeTokens.end() || it->second.mode != expectedMode ||
        it->second.ref != ref)
      return op->emitOpError("unmatched or mismatched ARef token on exit");
    if (failed(checkAsyncOpCompatibility(op, asyncOps, expectedMode)))
      return failure();
    if (it->second.stage && stage && it->second.stage != stage)
      return op->emitOpError("exit stage does not match enter stage");
    bool hasNonEmptyDim = true;
    for (MemRefType slotTy : cast<RefType>(ref.getType()).getSlotTypes())
      if (llvm::is_contained(slotTy.getShape(), int64_t(0)))
        hasNonEmptyDim = false;
    if (hasNonEmptyDim && !it->second.touched)
      return op->emitOpError(expectedMode == BorrowMode::Get
                                 ? "return lacks read access in get region"
                                 : "publication lacks write access in put "
                                   "region");
    // Each stream contributes a fixed arrival count to the ring barrier.
    // Lowering must not depend on which generation is visited first.
    auto &counts = expectedMode == BorrowMode::Put ? putArrivals : getArrivals;
    auto [count, first] = counts.try_emplace(ref, asyncOps.size());
    if (!first && count->second != asyncOps.size())
      return op->emitOpError(
          "inconsistent barrier arrival count for this channel and stream");

    const ActiveToken &active = it->second;
    if (cast<RefType>(ref.getType()).getBufferTypes().size() > 1 &&
        active.straightLine &&
        isa_and_nonnull<PutEnterOp, GetEnterOp>(tok.getDefiningOp())) {
      if (resource == "copy" && active.payloadCount &&
          llvm::all_of(asyncOps,
                       [](Attribute attr) {
                         return cast<AsyncOpAttr>(attr).getValue() !=
                                AsyncOpKind::None;
                       }) &&
          active.payloadCount != asyncOps.size())
        return op->emitOpError("bundled DMA requires one completion per copy");
      if (active.payloadCount == 1 &&
          isa<linalg::MatmulOp>(active.lastPayload) && asyncOps.size() != 1)
        return op->emitOpError("a single bundled MMA requires one completion");
    }
    activeTokens.erase(it);
    retiredTokens.insert(tok);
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
            "ARef loop may only carry ARef tokens or integer/index scalars");
    }

    auto savedActive = activeTokens;
    SmallVector<std::pair<Value, Value>> carriedPairs;
    for (auto [arg, init] :
         llvm::zip(loop.getRegionIterArgs(), loop.getInitArgs())) {
      if (!isa<buddy::aref::TokenType>(arg.getType()))
        continue;
      auto it = activeTokens.find(init);
      if (it == activeTokens.end())
        return loop.emitOpError(
            "loop carries an inactive or unknown ARef token");
      ActiveToken carried = it->second;
      activeTokens.erase(it);
      activeTokens[arg] = carried;
      carriedPairs.emplace_back(init, arg);
    }

    if (failed(checkBlock(*loop.getBody(), /*isStreamRoot=*/false)))
      return failure();

    auto yieldOp = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    DenseMap<Value, ActiveToken> postLoopActive;
    for (const auto &[tok, info] : activeTokens) {
      if (savedActive.count(tok))
        postLoopActive[tok] = info;
    }

    for (unsigned i = 0, e = loop.getNumResults(); i < e; ++i) {
      Value res = loop.getResult(i);
      if (!isa<buddy::aref::TokenType>(res.getType()))
        continue;
      Value init = loop.getInitArgs()[i];
      Value yielded = yieldOp.getOperand(i);
      auto yIt = activeTokens.find(yielded);
      if (yIt == activeTokens.end())
        return yieldOp.emitOpError("yielded ARef token is not active");
      const ActiveToken &orig = savedActive.at(init);
      if (yIt->second.ref != orig.ref || yIt->second.mode != orig.mode)
        return yieldOp.emitOpError(
            "loop-carried ARef token changes channel or put/get mode");
      ActiveToken merged = yIt->second;
      merged.touched |= orig.touched;
      activeTokens.erase(yIt);
      postLoopActive[res] = merged;
      retiredTokens.insert(init);
    }

    // Any remaining active token not present before the loop was leaked inside.
    for (const auto &[tok, _] : activeTokens) {
      if (!savedActive.count(tok))
        return loop.emitOpError("unbalanced ARef enter/exit across loop");
    }
    if (postLoopActive.size() != savedActive.size())
      return loop.emitOpError("unbalanced ARef enter/exit across loop");

    activeTokens = std::move(postLoopActive);
    return success();
  }

  LogicalResult checkIf(scf::IfOp ifOp) {
    for (Type resTy : ifOp.getResultTypes()) {
      if (!isa<buddy::aref::TokenType, IndexType, IntegerType>(resTy))
        return ifOp.emitOpError(
            "ARef scf.if may only yield ARef tokens or integer/index scalars");
    }
    if (ifOp.getNumResults() > 0 && ifOp.getElseRegion().empty())
      return ifOp.emitOpError(
          "ARef scf.if yielding values requires an else branch");

    auto savedActive = activeTokens;
    auto savedRetired = retiredTokens;

    if (failed(checkBlock(*ifOp.thenBlock(), /*isStreamRoot=*/false)))
      return failure();
    auto thenActive = activeTokens;
    auto thenRetired = retiredTokens;

    activeTokens = savedActive;
    retiredTokens = savedRetired;
    if (!ifOp.getElseRegion().empty()) {
      if (failed(checkBlock(*ifOp.elseBlock(), /*isStreamRoot=*/false)))
        return failure();
    }
    auto elseActive = activeTokens;
    auto elseRetired = retiredTokens;

    DenseMap<Value, ActiveToken> mergedActive;
    for (unsigned i = 0, e = ifOp.getNumResults(); i < e; ++i) {
      Value res = ifOp.getResult(i);
      if (!isa<buddy::aref::TokenType>(res.getType()))
        continue;
      Value tVal = ifOp.thenYield().getOperand(i);
      Value eVal = ifOp.elseYield().getOperand(i);
      auto tIt = thenActive.find(tVal);
      auto eIt = elseActive.find(eVal);
      if (tIt == thenActive.end() || eIt == elseActive.end() ||
          tIt->second.ref != eIt->second.ref ||
          tIt->second.mode != eIt->second.mode)
        return ifOp.emitOpError(
            "scf.if branches must yield matching active ARef tokens");
      ActiveToken info = tIt->second;
      info.touched &= eIt->second.touched;
      mergedActive[res] = info;
      thenActive.erase(tIt);
      elseActive.erase(eIt);
    }

    if (thenActive.size() != elseActive.size())
      return ifOp.emitOpError("unbalanced ARef enter/exit across scf.if");
    for (const auto &[tok, tInfo] : thenActive) {
      auto eIt = elseActive.find(tok);
      if (eIt == elseActive.end())
        return ifOp.emitOpError("unbalanced ARef enter/exit across scf.if");
      ActiveToken info = tInfo;
      info.touched |= eIt->second.touched;
      info.straightLine &= eIt->second.straightLine;
      mergedActive[tok] = info;
    }

    activeTokens = std::move(mergedActive);
    retiredTokens = std::move(thenRetired);
    retiredTokens.insert(elseRetired.begin(), elseRetired.end());
    return success();
  }

public:
  StreamVerifier(WithOp stream, std::string resource,
                 const DenseSet<Value> &channelBackingBuffers,
                 const DenseSet<Value> &loweredProgramBuffers)
      : stream(stream), resource(std::move(resource)),
        channelBackingBuffers(channelBackingBuffers),
        loweredProgramBuffers(loweredProgramBuffers) {}

  LogicalResult checkBlock(Block &block, bool isStreamRoot) {
    for (Operation &op : block) {
      for (Value v : op.getOperands()) {
        if (!isa<buddy::aref::TokenType>(v.getType()))
          continue;
        Region *defReg = v.getParentRegion();
        if (!defReg || !stream->isAncestor(defReg->getParentOp()))
          return op.emitOpError("ARef token escapes its defining stream");
        if (!isa_and_nonnull<ARefDialect>(op.getDialect()) &&
            !isa<scf::ForOp, scf::IfOp, scf::YieldOp>(op))
          return op.emitOpError(
              "ARef token passed to an unsupported operation");
      }

      if (auto put = dyn_cast<PutEnterOp>(op)) {
        if (failed(openRegion(&op, put.getRef(), put.getToken(),
                              put.getBuffers(), BorrowMode::Put,
                              put.getStage())))
          return failure();
      } else if (auto get = dyn_cast<GetEnterOp>(op)) {
        if (failed(openRegion(&op, get.getRef(), get.getToken(),
                              get.getBuffers(), BorrowMode::Get,
                              get.getStage())))
          return failure();
      } else if (auto buf = dyn_cast<BufferOp>(op)) {
        auto it = activeTokens.find(buf.getToken());
        if (it == activeTokens.end() || it->second.ref != buf.getRef())
          return buf.emitOpError(
              "aref.buffer requires an active token for the same channel");
        if (it->second.stage && buf.getStage() &&
            it->second.stage != buf.getStage())
          return buf.emitOpError(
              "aref.buffer stage does not match enter stage");
        for (Value view : buf.getBuffers()) {
          knownSlotBuffers.insert(view);
          slotBufferToToken[view] = buf.getToken();
        }
      } else if (auto putExit = dyn_cast<PutExitOp>(op)) {
        if (failed(closeRegion(&op, putExit.getRef(), putExit.getToken(),
                               putExit.getAsyncOps(), BorrowMode::Put,
                               putExit.getStage())))
          return failure();
      } else if (auto getExit = dyn_cast<GetExitOp>(op)) {
        if (failed(closeRegion(&op, getExit.getRef(), getExit.getToken(),
                               getExit.getAsyncOps(), BorrowMode::Get,
                               getExit.getStage())))
          return failure();
      } else if (isa<WaitBarrierOp>(op)) {
        // Lowered waits carry no data lease.
      } else if (isa<WaitStoreBarrierOp>(op)) {
        if (resource != "matrix" &&
            (resource != "copy" || stream.getEngine() == "storer"))
          return op.emitOpError("requires a loader or matrix stream");
      } else if (auto store = dyn_cast<ArriveStoreBarrierOp>(op)) {
        if (failed(checkAsyncOpCompatibility(&op, store.getAsyncOps(),
                                             BorrowMode::Get)))
          return failure();
      } else if (auto waitStore = dyn_cast<WaitStoreOp>(op)) {
        if (failed(verifyWaitStore(waitStore)))
          return failure();
      } else if (auto arrBar = dyn_cast<ArriveBarrierOp>(op)) {
        if (failed(checkAsyncOpCompatibility(&op, arrBar.getAsyncOps(),
                                             std::nullopt)))
          return failure();
      } else if (auto copy = dyn_cast<memref::CopyOp>(op)) {
        if (failed(verifyCopy(copy)))
          return failure();
      } else if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
        if (failed(verifyLinalg(linalgOp)))
          return failure();
      } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (failed(checkLoop(loop)))
          return failure();
      } else if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
        if (failed(checkIf(ifOp)))
          return failure();
      } else if (isa<scf::YieldOp>(op)) {
        continue;
      } else if (isa<ViewLikeOpInterface, memref::TransposeOp>(op)) {
        if (!isMemoryEffectFree(&op) || op.getNumRegions())
          return op.emitOpError("expected a pure ARef tile view");
        Value src = isa<memref::TransposeOp>(op)
                        ? cast<memref::TransposeOp>(op).getIn()
                        : cast<ViewLikeOpInterface>(op).getViewSource();
        Value root = peelViewRoot(src);
        if (knownSlotBuffers.contains(root) && slotBufferToToken.count(root)) {
          Value tok = slotBufferToToken[root];
          if (retiredTokens.contains(tok))
            return op.emitOpError("tile view uses an exited ARef region");
        }
      } else if (isa<memref::AllocaOp>(op)) {
        continue;
      } else if (op.getDialect() &&
                 (op.getDialect()->getNamespace() == "arith" ||
                  op.getDialect()->getNamespace() == "affine")) {
        if (!isMemoryEffectFree(&op) || failed(checkPureArithmetic(&op)))
          return failure();
      } else {
        return op.emitOpError("unsupported operation in ARef stream");
      }
    }

    if (isStreamRoot && !activeTokens.empty())
      return stream.emitOpError("unclosed ARef enter region at stream exit");
    return success();
  }
};

} // namespace

LogicalResult verifyARef(func::FuncOp fn) {
  auto abi = fn.getFunctionType().walk([](Type type) {
    return isa<RefType, buddy::aref::TokenType, BarrierType>(type)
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
    } else if (isa<ViewLikeOpInterface, memref::TransposeOp>(op)) {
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
  if (failed(parseProgramMachine(program, machine)))
    return failure();

  // Layer 1: Check backing storage ownership and single-producer partition
  // invariant on every `aref.create`.
  DenseSet<Value> channelBackingBuffers;
  bool hasLoweredBarriers = false;
  for (Operation &op : program.getBody().front()) {
    if (isa<InitBarrierOp>(op))
      hasLoweredBarriers = true;
    auto create = dyn_cast<CreateOp>(op);
    if (!create)
      continue;
    for (Value buf : create.getBuffers()) {
      Operation *def = buf.getDefiningOp();
      if (!isa_and_nonnull<memref::AllocOp, memref::AllocaOp>(def) ||
          def->getParentOp() != program.getOperation())
        return create.emitOpError(
            "expected multi-buffered memref.alloc/alloca declared in "
            "aref.program");
      if (!channelBackingBuffers.insert(buf).second)
        return create.emitOpError(
            "backing multi-buffer cannot be shared across multiple "
            "aref.create operations");
    }

    WithOp producerStream;
    bool hasPut = false, hasGet = false;
    for (Operation *user : create.getRef().getUsers()) {
      WithOp owner = user->getParentOfType<WithOp>();
      if (!owner)
        return user->emitOpError("ARef channel user must reside in aref.with");
      if (isa<PutEnterOp, PutExitOp>(user)) {
        hasPut = true;
        if (!producerStream)
          producerStream = owner;
        else if (producerStream != owner)
          return user->emitOpError(
              "an ARef channel cannot have multiple producer streams");
      } else if (isa<GetEnterOp, GetExitOp>(user)) {
        hasGet = true;
      }
    }
    if (hasPut != hasGet)
      return create.emitOpError(
          "ARef channel must have both producer put and consumer get regions");
  }

  // Layer 2: Verify each issuer stream statically.
  DenseSet<Value> loweredProgramBuffers;
  if (hasLoweredBarriers) {
    for (Operation &op : program.getBody().front()) {
      if (isa<memref::AllocOp, memref::AllocaOp>(op)) {
        Value buf = op.getResult(0);
        if (!channelBackingBuffers.contains(buf))
          loweredProgramBuffers.insert(buf);
      }
    }
  }
  for (auto stream : program.getBody().front().getOps<WithOp>()) {
    auto res = resolveStreamResource(stream, machine);
    if (failed(res))
      return failure();
    StreamVerifier sv(stream, *res, channelBackingBuffers,
                      loweredProgramBuffers);
    if (failed(sv.checkBlock(stream.getBody().front(), /*isStreamRoot=*/true)))
      return failure();
  }

  if (hasLoweredBarriers)
    return success();

  // Layer 3: Timing-independent cross-stream ring-barrier protocol, external
  // memory hazard & deadlock check.
  SimulationResult simCheck;
  return simulateARefProgram(fn, simCheck, /*machineOverride=*/nullptr,
                             /*tensors=*/nullptr,
                             /*timingIndependentCheck=*/true);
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
