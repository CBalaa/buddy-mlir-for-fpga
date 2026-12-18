//===- ARef.h - Logical asynchronous references ---------------*- C++ -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_DIALECT_AREF_AREF_H
#define BUDDY_DIALECT_AREF_AREF_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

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
void registerARefPasses();
mlir::LogicalResult verifyARef(mlir::func::FuncOp function);
mlir::LogicalResult verifyARef(mlir::ModuleOp module);
} // namespace buddy::aref

#endif // BUDDY_DIALECT_AREF_AREF_H
