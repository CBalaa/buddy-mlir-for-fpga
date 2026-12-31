//===- BDLPlan.h - BDL schedule and plan I/O -------------------*- C++ -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_DIALECT_BDL_PLAN_H
#define BUDDY_DIALECT_BDL_PLAN_H

#include "BDL/BDL.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <limits>

namespace buddy::bdl {

// Byte layout of the dense, padded SPM staging buffers.
struct Layout {
  explicit Layout(const BDLPlan &p) : p(p) {}
  const BDLPlan &p;
  int64_t aBytes() const { return p.tm * p.tk; }
  int64_t bBytes() const { return p.tn * p.tk; }
  int64_t cdBytes() const { return p.tm * p.tn * 4; }
  int64_t panels() const { return llvm::divideCeil(p.k, p.tk); }
  // The panel pipeline splits K equally between two input banks. Each
  // half must hold complete DMA panels, and an Acc tracks one bit per K32.
  int64_t panelsPerGroup() const { return p.vectorC() ? 1 : panels() / 2; }
  bool supportsVectorC() const {
    using Target = BDLTargetInfo;
    return p.tm == 2 * Target::mmaM && p.tn == 4 * Target::mmaN &&
           p.k >= 2 * Target::mmaK && p.k <= p.tk &&
           p.tk <= Target::pageSize / Target::mmaM &&
           llvm::isPowerOf2_64(p.tk) &&
           aBytes() + bBytes() <= Target::bankSize &&
           3 * cdBytes() <= Target::bankSize;
  }
  bool supportsPanelGroups() const {
    using Target = BDLTargetInfo;
    return p.tm == 2 * Target::mmaM && p.tn == 4 * Target::mmaN &&
           (p.tk == Target::pageSize / Target::mmaM ||
            ((p.tk == 64 || p.tk == 128) && p.k == 4 * p.tk)) &&
           p.k > 0 && p.k % (2 * p.tk) == 0 &&
           panelsPerGroup() <= Target::bankSize / (aBytes() + bBytes()) &&
           p.k / Target::mmaK <= std::numeric_limits<uint32_t>::digits;
  }
  // Only use after checking each product against the DDR window.
  int64_t packedBytes() const {
    if (!p.m || !p.n)
      return 0;
    int64_t m = llvm::divideCeil(p.m, p.tm), n = llvm::divideCeil(p.n, p.tn);
    return m * panels() * aBytes() + n * panels() * bBytes() +
           2 * m * n * cdBytes();
  }
  int64_t innerTiles() const {
    return p.order == "nm" ? llvm::divideCeil(p.m, p.tm)
                           : llvm::divideCeil(p.n, p.tn);
  }
  int64_t outerTiles() const {
    return p.order == "nm" ? llvm::divideCeil(p.n, p.tn)
                           : llvm::divideCeil(p.m, p.tm);
  }
  // Only complete single-panel Handoff programs may opt into this map.
  // Ordinal K selects registers and readers. Physical K selects tensor data.
  bool reverseK(int64_t tile) const {
    int64_t inner = innerTiles();
    return p.kOrder == "alternating" && inner > 0 && ((tile % inner) & 1);
  }
  int64_t physicalK(int64_t tile, int64_t ordinal) const {
    return reverseK(tile) ? p.tk / BDLTargetInfo::mmaK - 1 - ordinal : ordinal;
  }
  int64_t tiles() const {
    int64_t inner = innerTiles(), outer = outerTiles();
    if (outer && inner > std::numeric_limits<int64_t>::max() / outer)
      return std::numeric_limits<int64_t>::max();
    return inner * outer;
  }
  int64_t inputSlots() const {
    if (p.overlap())
      return panels();
    return p.inter() && panels() ? p.inputStages : std::min(p.depth, panels());
  }
  int64_t outputSlots() const { return p.inter() && !p.overlap() ? 2 : 1; }
  int64_t cSlots() const {
    return p.inter() && !p.overlap() ? p.inputStages : 1;
  }
  int64_t reg(const Instruction &i, int64_t tile) const {
    if (i.reg < BDLTargetInfo::mRegs || p.accGroups == 1)
      return i.reg;
    return i.reg + (tile & 1) * (p.tm / BDLTargetInfo::mmaM) *
                       (p.tn / BDLTargetInfo::mmaN);
  }
  static int64_t bankBase(int64_t bank) {
    return BDLTargetInfo::engineBase + bank * BDLTargetInfo::bankSize;
  }
  // The overlap schedule stores the product separately from the C addend.
  int64_t product() const {
    return p.vectorC() ? d(outputSlots()) : bankBase(2);
  }
  int64_t c(int64_t slot = 0) const {
    if (p.overlap())
      return product() + cdBytes();
    if (p.banks == "colored")
      return bankBase(slot) +
             llvm::alignTo(aBytes() + bBytes(), BDLTargetInfo::pageSize);
    return BDLTargetInfo::engineBase + slot * cdBytes();
  }
  int64_t d(int64_t slot = 0) const { return bankBase(3) + slot * cdBytes(); }
  int64_t pinnedA() const {
    return llvm::alignTo(c() + cdBytes(), BDLTargetInfo::pageSize);
  }
  int64_t slotStep() const {
    return p.banks == "compact" ? aBytes() + bBytes() : BDLTargetInfo::bankSize;
  }
  int64_t a(int64_t slot) const {
    if (p.overlap()) {
      int64_t count = panelsPerGroup(), index = slot % count;
      return b(slot - index) + count * bBytes() + index * aBytes();
    }
    if (p.banks == "colored")
      return bankBase(slot);
    // The third pair shares bank 0 with C, on separate pages.
    if (slot == 2)
      return llvm::alignTo(c(cSlots()), BDLTargetInfo::pageSize);
    return bankBase(1) + slot * slotStep();
  }
  // Static input slots alternate by panel. For odd panel counts the first
  // slot flips at a tile boundary, or a stripe boundary for resident input.
  int64_t address(const Instruction &i, int64_t tile, int64_t outer) const {
    int64_t addr = i.addr;
    if (reverseK(tile) && i.op == "rvm.load" &&
        (i.role == "A" || i.role == "B")) {
      int64_t base = i.role == "A" ? a(0) : b(0);
      int64_t kOffset = (addr - base) % p.tk;
      addr += p.tk - BDLTargetInfo::mmaK - 2 * kOffset;
    }
    if (p.overlap() || !p.inter() || !i.addr ||
        (p.vectorC() && i.op == "rvm.store"))
      return addr;
    if (i.role == "C")
      return addr + c(tile % cSlots()) - c();
    if (i.role != "A" && i.role != "B")
      return addr + (tile & 1) * cdBytes();
    if (p.pinFirstA && i.role == "A" && tile % innerTiles() == 0)
      return addr + pinnedA() - a(0);
    int64_t phase = p.resident && i.role[0] == p.residentRole() ? outer : tile;
    if (p.inputStages == 3)
      return addr + (i.role == "A" ? a(phase % 3) - a(0) : b(phase % 3) - b(0));
    if (!(panels() & phase & 1))
      return addr;
    return addr + (addr < a(1) ? slotStep() : -slotStep());
  }
  int64_t b(int64_t slot) const {
    // The low half occupies the start of bank 1, the high half the end
    // of bank 0. Each contains all its packed B panels followed by A.
    if (p.overlap()) {
      int64_t count = panelsPerGroup();
      // Mirrored M rows read K in opposite directions. Align both B
      // halves to bank starts so a single XOR selects the opposite bank.
      if (p.reuseBRegisters)
        return bankBase(1 - slot / 2) + (slot & 1) * bBytes();
      int64_t base = bankBase(1);
      if (slot >= count)
        base -= count * (aBytes() + bBytes());
      return base + (slot % count) * bBytes();
    }
    // Rotate B in reverse order (0, 2, 1). Every bank has its own
    // non-overlapping A/B/C regions. B's phase may advance by stripe.
    if (p.banks == "colored" && slot)
      slot = 3 - slot;
    return a(slot) + aBytes();
  }
};

// Select the ordinary matrix-issue policy from the physical tile, its
// register budget and its buffer ownership protocol.
enum class MatrixSchedule { Original, LateWriteback, Handoff, ColumnPairs };
MatrixSchedule matrixSchedule(const BDLPlan &plan);

// Read the ownership protocol recorded alongside the explicit issue list.
// Missing metadata keeps the original single-step handoff.
inline int64_t deferredKSteps(const BDLPlan &p) {
  return p.accHandoff ? p.handoffSteps : 0;
}

// Keep all transfer points inside the body when extending the handoff.
// Only the scheduler selects this policy for a newly generated issue list.
inline bool supportsTwoStepHandoff(const BDLPlan &p) {
  if (matrixSchedule(p) != MatrixSchedule::Handoff)
    return false;
  int64_t steps = p.tk / BDLTargetInfo::mmaK;
  int64_t accs = (p.tm / BDLTargetInfo::mmaM) * (p.tn / BDLTargetInfo::mmaN);
  int64_t body = accs * (steps - 2);
  return steps > 2 && p.prefetchAt <= body && p.writebackWaitAt <= body &&
         p.drainAt <= body && p.writebackAt <= body;
}

// One short reduction per output slot, with no stripe change or slot reuse.
// Unrolling this pair lets the C compiler fold all tile and stage guards.
inline bool unrollOutputPair(const Layout &l) {
  return matrixSchedule(l.p) == MatrixSchedule::LateWriteback &&
         l.outerTiles() == 1 && l.innerTiles() == l.outputSlots();
}

// Return the first failed proof or the empty string on success. The planner
// can retry a smaller candidate without suppressing diagnostics globally.
std::string verifyPlan(const BDLPlan &plan);
// The caller must validate the physical layout before checking the issues.
std::string verifyPanelPipeline(const BDLPlan &plan);
// Wait placement changes the issue list directly, with no extra IR metadata.
enum class WaitPlacement { Original, EarlyInput, LateWrite, Edges };
// Overlap the first input transfers with C, or choose a first-panel MMA
// at which to submit the previous tile's epilogue in a cross-tile schedule.
enum class SoftwarePipeline { Off, Early, Middle, Late };
std::string schedule(BDLPlan &plan, bool autoResident = false,
                     WaitPlacement placement = WaitPlacement::Original,
                     SoftwarePipeline swPipeline = SoftwarePipeline::Off,
                     bool earlyArrival = false, bool columnTail = false);
// Schedule an automatic target candidate with a verified forward fallback.
// A rejected candidate leaves the caller's plan unchanged.
bool selectAutomaticGemmSchedule(BDLPlan &plan, bool autoResident = false);
void writePlan(mlir::ModuleOp module, const BDLPlan &plan);
mlir::FailureOr<BDLPlan> readPlan(mlir::ModuleOp module);
void emitProgram(mlir::ModuleOp module, const BDLPlan &plan);
void printPlan(const BDLPlan &plan, llvm::raw_ostream &os);
} // namespace buddy::bdl

#endif
