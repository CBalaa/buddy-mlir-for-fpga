//===- ARefSchedule.h - ARef scheduling passes -----------------*- C++ -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_ANALYSIS_AREFSCHEDULE_H
#define BUDDY_ANALYSIS_AREFSCHEDULE_H

#include "Analysis/ARefMachine.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"

namespace mlir {
class ModuleOp;
namespace func {
class FuncOp;
}
} // namespace mlir

namespace buddy::aref {
struct ScheduleOptions {
  std::string pipeline = "both", order = "nm";
  int64_t tm = 32, tn = 32, depth = 2, window = 4;
  bool reuse = true;
  Machine machine;
};
// Ordinal ranges in traversal order. -1 extends to the end. An empty tile
// range queries global counts. Non-first panel chunks consume the preceding
// chunk's accumulator. The caller must join chunks in increasing K order.
struct GraphRange {
  int64_t firstTile = 0, tileCount = -1, firstPanel = 0, panelCount = -1;
};
mlir::LogicalResult buildGraph(mlir::func::FuncOp fn,
                               const ScheduleOptions &options, Graph &graph,
                               GraphRange range = {});
// Recreate the same deterministic schedule from its self-contained recipe.
// This lets a pass consuming the schedule stream arbitrarily long K loops.
struct ScheduleSlice {
  ScheduleOptions options;
  Graph graph;
  Schedule schedule;
};
mlir::LogicalResult firstSlice(mlir::func::FuncOp fn, ScheduleSlice &slice);
mlir::LogicalResult refreshSchedule(mlir::func::FuncOp fn);
void projectLegacyStages(mlir::func::FuncOp fn);
mlir::LogicalResult verifyScheduled(mlir::func::FuncOp fn);
void registerARefSchedulePasses();
} // namespace buddy::aref
#endif
