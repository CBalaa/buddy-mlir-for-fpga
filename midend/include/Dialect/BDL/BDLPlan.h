//===- BDLPlan.h - BDL schedule and plan I/O -------------------*- C++ -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_DIALECT_BDL_PLAN_H
#define BUDDY_DIALECT_BDL_PLAN_H

#include "BDL/BDL.h"
#include "llvm/Support/MathExtras.h"

namespace buddy::bdl {

// Byte layout of the dense, padded SPM staging buffers.
struct Layout {
  explicit Layout(const BDLPlan &p) : p(p) {}
  const BDLPlan &p;
  int64_t aBytes() const { return p.tm * p.tk; }
  int64_t bBytes() const { return p.tn * p.tk; }
  int64_t cdBytes() const { return p.tm * p.tn * 4; }
  int64_t panels() const { return llvm::divideCeil(p.k, p.tk); }
  // Only use after checking each product against the DDR window.
  int64_t packedBytes() const {
    if (!p.m || !p.n)
      return 0;
    int64_t m = llvm::divideCeil(p.m, p.tm), n = llvm::divideCeil(p.n, p.tn);
    return m * panels() * aBytes() + n * panels() * bBytes() +
           2 * m * n * cdBytes();
  }
  int64_t c() const { return BDLTargetInfo::engineBase; }
  int64_t d() const { return c() + 3 * BDLTargetInfo::bankSize; }
  int64_t a(int64_t slot) const {
    int64_t step =
        p.banks == "compact" ? aBytes() + bBytes() : BDLTargetInfo::bankSize;
    return c() + BDLTargetInfo::bankSize + slot * step;
  }
  int64_t b(int64_t slot) const { return a(slot) + aBytes(); }
};

// Return the first failed proof or the empty string on success. The planner
// can retry a smaller candidate without suppressing diagnostics globally.
std::string verifyPlan(const BDLPlan &plan);
std::string schedule(BDLPlan &plan, bool autoResident = false);
void writePlan(mlir::ModuleOp module, const BDLPlan &plan);
mlir::FailureOr<BDLPlan> readPlan(mlir::ModuleOp module);
void emitProgram(mlir::ModuleOp module, const BDLPlan &plan);
void printPlan(const BDLPlan &plan, llvm::raw_ostream &os);
} // namespace buddy::bdl

#endif
