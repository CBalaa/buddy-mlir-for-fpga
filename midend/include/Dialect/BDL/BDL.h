//===- BDL.h - BDLv1-mini issue stream -------------------------*- C++ -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_DIALECT_BDL_BDL_H
#define BUDDY_DIALECT_BDL_BDL_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include <cstdint>
#include <string>
#include <vector>

#include "BDL/BDLDialect.h.inc"

namespace buddy::bdl {
struct BDLTargetInfo {
  static constexpr int64_t defaultBase = 0x00a00000;
  static constexpr int64_t engineBase = 0x10000000;
  static constexpr int64_t bankSize = 65536, numBanks = 4, pageSize = 4096;
  // Non-cacheable DDR window mapped by the reference runtime.
  static constexpr int64_t workspaceBytes = 0x90000000LL - 0x80200000LL;
  static constexpr int64_t mRegs = 8, accRegs = 8;
  static constexpr int64_t mmaM = 16, mmaN = 16, mmaK = 32;
  static constexpr int64_t events = 64, waitSlots = 14;

  // Initial planning choices. A candidate still has to pass verification.
  static constexpr int64_t tileM = 32, tileN = 32, tileK = 256;
  static constexpr int64_t depth = 2, groups = 2;
  static constexpr const char *mode = "double-buffer", *banks = "split";
};

// One E6 issue in a tile program. Execute program for n outer, m inner.
// repeat.begin(count) ... repeat.end loops over pairs of K panels. Within
// this loop, the DMA panel ordinal is 2 * iteration + panel.
// event.bind(id), event.wait(id,count), event.clear(id), event.ack(id),
// event.unbind(id), rvm.arrive(id). For a resident B, dma.load(first=true)
// runs only at m=0. At m>0 event.wait(first=true) discounts the skipped
// transfers (one B panel, or two in an overlap group).
// dma.load/dma.store(id,desc,addr,role,panel) are producer-only and submit
// one packed padded block. role A/B/C/D maps to descriptor 0/1/2/3.
// rvm.config, rvm.load(reg,addr,stride,role), rvm.mma(reg,lhs,rhs),
// rvm.mul(reg,lhs,rhs) initializes the Acc without reading its old value.
// rvm.store(reg,addr,stride), rvv.relu(addr,count), rvv.fence.
// rvv.add(addr,lhs,rhs,count) uses three SPM addresses, rvv.arrive(id)
// reports completion of the preceding vector work.
// Acc registers use indices 8..15, M registers 0..7. Addresses are engine
// virtual addresses, strides in bytes, RVV count in i32 elements.
struct Instruction {
  std::string op;
  int64_t id = 0, count = 0, desc = 0, addr = 0, reg = 0, lhs = 0, rhs = 0,
          stride = 0, panel = 0, delta = 0;
  std::string role;
  bool first = false;
};

struct BDLPlan {
  int64_t m = 0, n = 0, k = 0;
  int64_t tm = BDLTargetInfo::tileM, tn = BDLTargetInfo::tileN,
          tk = BDLTargetInfo::tileK;
  int64_t depth = BDLTargetInfo::depth, groups = BDLTargetInfo::groups;
  bool nk = false, init = false, inplace = false, relu = false,
       resident = false;
  std::string mode = BDLTargetInfo::mode, banks = BDLTargetInfo::banks;
  // Missing policy metadata denotes an older, explicitly scheduled program.
  // New lowering requests select the target schedule automatically.
  std::string gemmSchedule = "legacy";
  // The K address map is explicit. Missing metadata preserves the original
  // forward traversal, including when reading an existing issue stream.
  std::string kOrder = "forward";
  bool retainB = false;
  // Empty denotes an existing single-tile v1 program.
  std::string pipeline, order = "nm";
  bool bFirst = false, inputsFirst = false;
  int64_t retireAt = 1;
  // RVM consumes events by default. RVV requires explicit matrix drains.
  std::string eventConsumer = "rvm";
  // Overlap groups two panel transfers per operand under a single wait.
  std::string panelPipeline = "off";
  // One RVV wait for DMA(C) and the RVM product stores in the same tile.
  bool joinCProduct = false;
  bool reuseBRegisters = false;
  bool hoistZeroSlice = false;
  bool overlap() const { return panelPipeline == "overlap"; }
  bool vectorC() const { return panelPipeline == "vector-c"; }
  bool vectorAdd() const { return overlap() || vectorC(); }
  // Carry the outstanding E2 from the final m.arrive to the next tile.
  bool deferDrain = false;
  // Independent issue points count MMAs of the current output tile. The
  // legacy schedule has no such points and retains its original encoding.
  int64_t drainAt = 0, prefetchAt = 0, writebackAt = 0, writebackWaitAt = 0;
  int64_t inputStages = 2, accGroups = 1;
  bool interleaveCD = false;
  std::string inputEvents = "split";
  // Reload each M register after its final reader. In a handoff the first
  // accHandoff MMAs of t precede the E2 arrival covering D(t-1).
  bool lastUse = false;
  int64_t accHandoff = 0;
  // Older streams carry one final K step. Extended schedules record their
  // ownership protocol explicitly so reading never reschedules a program.
  int64_t handoffSteps = 1;
  // In nm order retain the first A tile in a dedicated slot for all stripes.
  bool pinFirstA = false;
  // Use row-major C/D coordinates with distinct, full-tile DMA descriptors.
  bool directCD = false;
  bool independent() const { return drainAt != 0; }
  bool inter() const { return pipeline == "inter" || pipeline == "both"; }
  char residentRole() const { return order == "nm" ? 'B' : 'A'; }
  std::vector<Instruction> program;
};

mlir::FailureOr<BDLPlan> readProgram(mlir::ModuleOp module);
void registerBDLPasses();

} // namespace buddy::bdl

#endif
