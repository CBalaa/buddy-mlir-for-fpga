//===- ARef.h - Triton-style asynchronous references ------------*- C++ -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_DIALECT_AREF_AREF_H
#define BUDDY_DIALECT_AREF_AREF_H

#include "Analysis/ARefMachine.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/JSON.h"

#include "ARef/ARefDialect.h.inc"
#include "ARef/ARefEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "ARef/ARefAttrs.h.inc"

namespace buddy::aref {
using AsyncOpAttr = AsyncOpKindAttr;
} // namespace buddy::aref

#define GET_TYPEDEF_CLASSES
#include "ARef/ARefTypes.h.inc"

#define GET_OP_CLASSES
#include "ARef/ARef.h.inc"

namespace mlir {
class ModuleOp;
namespace func {
class FuncOp;
}
} // namespace mlir

namespace buddy::aref {

Machine defaultMachine();
mlir::DictionaryAttr machineToAttr(mlir::MLIRContext *ctx,
                                   const Machine &machine);
mlir::LogicalResult parseMachineAttr(mlir::Operation *op,
                                     mlir::DictionaryAttr attr,
                                     Machine &machine);
mlir::LogicalResult parseProgramMachine(ProgramOp program, Machine &machine);
mlir::LogicalResult parseMachineJson(mlir::Operation *op, llvm::StringRef text,
                                     Machine &machine);
llvm::json::Object machineToJson(const Machine &machine);
mlir::FailureOr<std::string> resolveStreamResource(WithOp stream,
                                                   const Machine &machine);
// After resolveStreamResource validates the local index, map it to the
// resource-wide FIFO number used in schedules and replay.
int64_t resolveStreamIssuer(WithOp stream, const Machine &machine);
mlir::ArrayAttr makeAsyncOpArrayAttr(mlir::MLIRContext *ctx,
                                     llvm::ArrayRef<AsyncOpKind> kinds);
llvm::SmallVector<AsyncOpKind> parseAsyncOpArrayAttr(mlir::ArrayAttr attr);

mlir::LogicalResult assignARefStagePhase(mlir::func::FuncOp function);
mlir::LogicalResult lowerARefToBarriers(mlir::func::FuncOp function);

void registerARefPasses();
mlir::LogicalResult verifyARef(mlir::func::FuncOp function);
mlir::LogicalResult verifyARef(mlir::ModuleOp module);

} // namespace buddy::aref

#endif // BUDDY_DIALECT_AREF_AREF_H
