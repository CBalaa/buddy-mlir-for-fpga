//===- ARefGemmInternal.h - Shared GEMM recognition checks ----*- C++ -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_ANALYSIS_AREFGEMMINTERNAL_H
#define BUDDY_ANALYSIS_AREFGEMMINTERNAL_H

#include "Analysis/ARefGemm.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"

namespace mlir::memref {
class DeallocOp;
}

namespace buddy::aref {
bool signedDot(mlir::linalg::MatmulOp dot);
bool zeroFill(mlir::linalg::FillOp fill, mlir::Value acc);
mlir::Value privateRoot(mlir::Value v);
mlir::LogicalResult checkDeallocation(mlir::memref::DeallocOp free);
mlir::SmallVector<mlir::Type> gridTypes(mlir::OpBuilder &b,
                                        const GemmSpec &spec);
void wrapGridForHost(mlir::func::FuncOp fn, const GemmSpec &spec);
// The full arm supplies the unmasked A, B, C load and C store metadata.
// Task IDs and version numbers are always reconstructed after retiling.
struct GridOrigins {
  mlir::DictionaryAttr access[4];
};
mlir::LogicalResult normalizeGrid(mlir::func::FuncOp fn, GridOrigins &origins);
void registerARefGridHostPass();
} // namespace buddy::aref

#endif
