//===- ARefSimulator.h - Independent in-order ARef simulator ----*- C++ -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_ANALYSIS_AREFSIMULATOR_H
#define BUDDY_ANALYSIS_AREFSIMULATOR_H

#include "Analysis/ARefMachine.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/Support/JSON.h"
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mlir {
class ModuleOp;
namespace func {
class FuncOp;
}
} // namespace mlir

namespace buddy::aref {

// Raw byte buffer + logical dimensions for functional simulation of entry args.
struct SimTensor {
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  unsigned elementBytes = 1;
  bool isSigned = true;
  std::vector<uint8_t> bytes;
};

struct SimulationResult {
  Machine machine;
  Graph traceGraph;
  Schedule schedule;
  llvm::json::Object report;
};

// Execute an explicit multi-issuer `aref.program` directly on the strict
// in-order abstract machine without consulting any internal compiler DAG or
// static scheduling algorithm. Optionally executes all tile copies and Linalg
// payloads functionally on `tensors` (matching `fn` arguments).
mlir::LogicalResult
simulateARefProgram(mlir::func::FuncOp fn, SimulationResult &result,
                    const Machine *machineOverride = nullptr,
                    std::vector<SimTensor> *tensors = nullptr,
                    bool timingIndependentCheck = false);

void registerARefSimulatorPasses();

} // namespace buddy::aref

#endif // BUDDY_ANALYSIS_AREFSIMULATOR_H
