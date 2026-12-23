//===- ARefGemm.h - Static GEMM tile recognition --------------*- C++ -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_ANALYSIS_AREFGEMM_H
#define BUDDY_ANALYSIS_AREFGEMM_H

#include "mlir/Support/LogicalResult.h"
#include <cstdint>

namespace mlir::linalg {
class FillOp;
class GenericOp;
class MatmulOp;
} // namespace mlir::linalg
namespace mlir::func {
class FuncOp;
}
namespace mlir {
class ModuleOp;
class Operation;
class Value;
} // namespace mlir

namespace buddy::aref {
// Logical shapes are always M,K and K,N. nk denotes physical B storage.
// zero means an explicit zero fill, inplace means one ABI argument for C/D.
struct GemmSpec {
  int64_t m, n, k;
  bool nk, zero, inplace, relu;
};

bool signedDot(mlir::linalg::MatmulOp dot);
bool zeroFill(mlir::linalg::FillOp fill, mlir::Value acc);
bool signedRelu(mlir::linalg::GenericOp op, mlir::Value acc);

// Verify existing Contract inputs before touching their buffer or task graph.
// Ordinary untiled GEMM is a kernel entry whose output must not overlap A/B.
// The host and device entry points enforce this at the ABI boundary.
mlir::LogicalResult prepareGemmTiles(mlir::ModuleOp module, int64_t panel);

// Reconstruct the entire operation, including K coverage, from synchronous SSA
// or from an explicit multi-issuer ARef program. No frontend-provided shape,
// layout or fusion hints are trusted.
mlir::FailureOr<GemmSpec> analyzeGemm(mlir::func::FuncOp fn);
mlir::FailureOr<GemmSpec> analyzeARefProgramGemm(mlir::func::FuncOp fn);

// Auxiliary index arithmetic must be defined even when dropped by lowering.
mlir::LogicalResult checkIndexArithmetic(mlir::Operation *op);

void registerARefGemmPasses();
} // namespace buddy::aref
#endif
