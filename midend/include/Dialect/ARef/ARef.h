//===- ARef.h - Multi-issuer in-order asynchronous dialect ------*- C++ -*-===//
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
#include "llvm/ADT/Hashing.h"
#include "llvm/Support/JSON.h"

namespace buddy::aref {
enum class LeaseKind : uint32_t { Read = 0, Write = 1, Modify = 2 };

inline llvm::hash_code hash_value(LeaseKind kind) {
  return llvm::hash_value(static_cast<uint32_t>(kind));
}
} // namespace buddy::aref

#include "ARef/ARefDialect.h.inc"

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
mlir::LogicalResult parseMachineJson(mlir::Operation *op, llvm::StringRef text,
                                     Machine &machine);
llvm::json::Object machineToJson(const Machine &machine);
mlir::FailureOr<std::string> resolveStreamResource(WithOp stream,
                                                   const Machine &machine);

void registerARefPasses();
mlir::LogicalResult verifyARef(mlir::func::FuncOp function);
mlir::LogicalResult verifyARef(mlir::ModuleOp module);

} // namespace buddy::aref

#endif // BUDDY_DIALECT_AREF_AREF_H
