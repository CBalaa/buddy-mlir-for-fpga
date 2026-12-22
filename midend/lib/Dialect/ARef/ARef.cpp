//===- ARef.cpp - Logical asynchronous references ------------------------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "ARef/ARef.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace buddy::aref;

#include "ARef/ARefDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "ARef/ARefTypes.cpp.inc"

#define GET_OP_CLASSES
#include "ARef/ARef.cpp.inc"

void ARefDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "ARef/ARefTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "ARef/ARef.cpp.inc"
      >();
}

void CopyOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  effects.emplace_back(MemoryEffects::Read::get(),
                       &getOperation()->getOpOperand(0));
  effects.emplace_back(MemoryEffects::Write::get(),
                       &getOperation()->getOpOperand(1));
}

LogicalResult CopyOp::verify() {
  auto src = getSource().getType();
  auto dst = getTarget().getType();
  if (src.getElementType() != dst.getElementType() ||
      failed(verifyCompatibleShape(src, dst)))
    return emitOpError("expects compatible source and destination tiles");
  return success();
}

LogicalResult DeallocOp::verify() {
  if (getDone().empty())
    return emitOpError("requires a completion dependency");
  return success();
}

LogicalResult ExecuteOp::verify() {
  Block &body = getBody().front();
  if (!body.getArguments().empty() || !llvm::hasSingleElement(body) ||
      !isa<linalg::LinalgOp>(body.front()) || body.front().getNumResults() ||
      !cast<linalg::LinalgOp>(body.front()).hasPureBufferSemantics())
    return emitOpError("expects a single bufferized Linalg operation");
  // Effects are derived from the Linalg operands. Reject hidden accesses
  // through captured memrefs, calls and nested asynchronous operations.
  WalkResult result = body.front().walk([&](Operation *nested) {
    // Linalg generic accepts arbitrary scalar input types. A token passed
    // as a scalar would survive inlining even after its producer is erased.
    auto handle = [](Type type) {
      return isa<RefType, LeaseType, TokenType>(type);
    };
    if (llvm::any_of(nested->getOperandTypes(), handle) ||
        llvm::any_of(nested->getResultTypes(), handle))
      return WalkResult::interrupt();
    if (nested == &body.front() || isa<linalg::YieldOp>(nested))
      return WalkResult::advance();
    if (!isMemoryEffectFree(nested) ||
        llvm::any_of(nested->getOperandTypes(), llvm::IsaPred<BaseMemRefType>))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return emitOpError("unexpected effect in Linalg scalar computation or "
                       "captured ARef handle");
  return success();
}
