//===- BDLVerify.cpp - Verify BDL resource and completion proofs ----------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "BDL/BDLPlan.h"
#include "llvm/ADT/StringRef.h"
#include <array>
#include <optional>

using namespace buddy::bdl;
using llvm::StringRef;

MatrixSchedule buddy::bdl::matrixSchedule(const BDLPlan &p) {
  using Target = BDLTargetInfo;
  if (p.gemmSchedule != "auto" || p.vectorAdd() || p.pipeline != "both" ||
      p.mode != "double-buffer" || p.depth != 2 || p.groups != 1 ||
      p.eventConsumer != "rvv" || p.order != "nm" || !p.resident || !p.nk ||
      !p.init || p.inplace || p.relu || p.directCD ||
      (p.pinFirstA && p.handoffSteps != 1) || p.tm <= 0 || p.tn <= 0 ||
      p.tk <= 0 || p.m <= 0 || p.n <= 0 || p.k <= 0 || p.m % p.tm ||
      p.n % p.tn || p.k % p.tk)
    return MatrixSchedule::Original;

  Layout l(p);
  int64_t rows = p.tm / Target::mmaM, cols = p.tn / Target::mmaN;
  int64_t steps = p.tk / Target::mmaK;
  // Two A rows share each B column. A second set of row registers
  // permits the next A to load while both rows still have readers.
  if (rows != 2 || cols != 2 * rows || 2 * rows + cols > Target::mRegs ||
      rows * cols > Target::accRegs || steps < 2)
    return MatrixSchedule::Original;
  if (!p.independent() && l.panels() == p.depth && p.banks == "split")
    return MatrixSchedule::ColumnPairs;
  if (!p.independent() || !p.lastUse || !p.deferDrain || l.panels() != 1 ||
      p.accHandoff != rows || p.accGroups != 1 || p.interleaveCD ||
      p.inputStages != 3 || p.inputEvents != "merged" || p.banks != "colored")
    return MatrixSchedule::Original;

  // With a single main-loop step, overlap the final stores with the
  // opposite output slot's DMA. Longer reductions can pipeline the next
  // tile's first step through the previous tile's last step.
  return steps == 2 ? MatrixSchedule::LateWriteback : MatrixSchedule::Handoff;
}

namespace {
using Target = BDLTargetInfo;

// Keep the interpreter independent of the scheduler. Validate addresses
// against the packed tensor ABI, then reconstruct the effects of each issue.
std::string checkLayout(const BDLPlan &p) {
  if (p.gemmSchedule != "auto" && p.gemmSchedule != "legacy")
    return "unknown GEMM schedule";
  if (p.handoffSteps != 1 && p.handoffSteps != 2)
    return "handoff_steps must be one or two";
  if (p.kOrder != "forward" && p.kOrder != "alternating")
    return "unknown K traversal";
  bool overlap = p.panelPipeline == "overlap";
  if ((p.reuseBRegisters || p.joinCProduct) &&
      (!overlap || p.tk <= 0 || p.k / p.tk != 4))
    return "join-c-product and B register reuse require four-panel overlap";
  if (!p.vectorAdd() && p.panelPipeline != "off")
    return "unknown panel pipeline";
  if (p.vectorC() &&
      (!Layout(p).supportsVectorC() || p.m <= 0 || p.n <= 0 || p.m % p.tm ||
       p.n % p.tn || !p.nk || !p.init || p.inplace || p.relu ||
       p.order != "nm" || p.pipeline != "both" || p.mode != "double-buffer" ||
       p.eventConsumer != "rvv" || !p.resident || p.groups != 1 ||
       p.banks != "split" || !p.inputsFirst || p.independent() ||
       p.deferDrain || p.retireAt != 2 * Target::accRegs))
    return "vector-c requires a single padded K panel, full 32x64 tiles, "
           "separate C/D, NK layout and resident B with RVV double buffering";
  if (overlap &&
      (!Layout(p).supportsPanelGroups() || p.m <= 0 || p.n <= 0 || p.m % 32 ||
       p.n % 64 || !p.nk || !p.init || p.inplace || p.relu || p.order != "nm" ||
       p.pipeline != "both" || p.mode != "double-buffer" ||
       p.eventConsumer != "rvv" || !p.resident || p.groups != 1 ||
       p.banks != "split" || !p.inputsFirst || p.independent() || p.deferDrain))
    return "panel overlap requires full 32x64 tiles, two equal K groups "
           "fitting one bank each, separate "
           "C/D, NK layout and resident B with RVV double buffering";
  if (p.m < 0 || p.n < 0 || p.k < 0)
    return "negative GEMM extent";
  if (!p.init && p.inplace)
    return "in-place C update requires a C input";
  if (p.mode != "serial" && p.mode != "double-buffer" &&
      p.mode != "merge-ab-drain")
    return "unknown synchronization mode";
  if (p.eventConsumer != "rvm" && p.eventConsumer != "rvv")
    return "unknown event consumer";
  if (p.eventConsumer == "rvv" &&
      (!p.inter() || p.mode != "double-buffer" || p.relu))
    return "RVV event consumer requires cross-tile double-buffer without ReLU";
  if (p.depth != (p.mode == "serial" ? 1 : 2))
    return "buffer depth incompatible with synchronization mode";
  if (p.order != "nm" && (p.pipeline.empty() || p.order != "mn"))
    return "invalid output tile traversal";
  if (!p.pipeline.empty() && p.pipeline != "serial" && p.pipeline != "intra" &&
      !p.inter())
    return "unknown BDL pipeline";
  if ((!p.pipeline.empty() && (p.pipeline == "serial") != (p.depth == 1)) ||
      (p.pipeline == "inter" && p.mode != "double-buffer"))
    return "pipeline incompatible with synchronization mode";
  if (p.banks != "split" && p.banks != "compact" && p.banks != "colored")
    return "unknown SPM bank policy";
  if (p.banks == "colored" && (!p.independent() || p.inputStages != 3))
    return "colored SPM requires three independent input stages";
  if (p.groups != 1 && p.groups != 2)
    return "expected one or two M register groups";
  if (p.lastUse && p.groups != 1)
    return "last-use loads require one M register group";
  auto valid = [](int64_t tile, int64_t min, int64_t max) {
    return tile >= min && tile <= max && llvm::isPowerOf2_64(tile);
  };
  if (!valid(p.tm, Target::mmaM, 64) || !valid(p.tn, Target::mmaN, 64) ||
      !valid(p.tk, Target::mmaK, Target::pageSize / Target::mmaM))
    return "unsupported tile dimensions or RVM page crossing";
  int64_t rows = p.tm / Target::mmaM, cols = p.tn / Target::mmaN;
  if ((rows + cols) * p.groups > Target::mRegs)
    return "insufficient M registers for live operand groups";
  if (rows * cols > Target::accRegs)
    return "insufficient Acc registers for output tile";
  if (p.pinFirstA && p.handoffSteps != 1)
    return "pinned A requires single-step handoff ownership";
  if (p.handoffSteps == 2 && !supportsTwoStepHandoff(p))
    return "two-step handoff requires a supported register layout and "
           "transfer points inside its reduced MMA body";

  Layout l(p);
  // The matrix operations in this ABI are signed INT8 products and
  // non-saturating INT32 accumulations. Reversing complete K32 slices is
  // a bijection, preserving the final bits under addition modulo 2^32.
  // Restrict that proof to the established full, single-panel handoff.
  if (p.kOrder == "alternating" &&
      (p.k != p.tk || p.m % p.tm || p.n % p.tn ||
       matrixSchedule(p) != MatrixSchedule::Handoff || deferredKSteps(p) != 1))
    return "alternating K requires a full single-panel integer handoff";
  if (p.retainB && (p.kOrder != "alternating" || l.innerTiles() < 2))
    return "B register retention requires alternating K within a stripe";
  if (p.pinFirstA && (!p.independent() || p.inputStages != 3 ||
                      p.banks != "colored" || p.order != "nm" || !p.resident ||
                      p.inputEvents != "merged" || l.outerTiles() < 2))
    return "pinned A requires three colored stages, merged inputs and "
           "resident B across multiple N stripes";
  if (p.directCD && (!p.independent() || !p.init || p.inplace || p.relu ||
                     p.m % p.tm || p.n % p.tn || p.m > 65536 || p.n > 65536 ||
                     (p.tn != 32 && p.tn != 64) || l.panels() != 1))
    return "direct C/D requires independent single-panel GEMM with separate "
           "C and D, full 32- or 64-column tiles and 16-bit coordinates";
  if (p.independent()) {
    if (!p.inter() || !p.deferDrain || p.eventConsumer != "rvv" ||
        l.panels() != 1)
      return "independent schedule requires deferred single-panel RVV events";
    int64_t steps = p.tk / Target::mmaK;
    if (p.accHandoff && (!p.lastUse || p.interleaveCD ||
                         p.inputEvents != "merged" || p.accGroups != 1 ||
                         steps < 2 || p.accHandoff < 1 || p.accHandoff >= cols))
      return "invalid per-Acc handoff configuration";
    // In a handoff, the leading MMAs precede the previous E2 arrival.
    // Deferred K steps run in the next iteration or in the epilogue.
    int64_t limit = rows * cols * (steps - deferredKSteps(p));
    for (int64_t point :
         {p.drainAt, p.prefetchAt, p.writebackAt, p.writebackWaitAt})
      if (point <= p.accHandoff || point > limit)
        return "independent issue point outside the MMA range";
    if (p.inputStages != 2 && p.inputStages != 3)
      return "expected two or three input stages";
    if (p.inputStages == 3 && p.banks == "compact")
      return "three input stages require split or colored SPM banks";
    if ((p.accGroups != 1 && p.accGroups != 2) ||
        rows * cols * p.accGroups > Target::accRegs)
      return "invalid or oversized Acc register groups";
    if (p.interleaveCD && p.accGroups != 2)
      return "interleaved C/D requires two Acc groups";
    if (p.inputEvents != "split" && p.inputEvents != "merged")
      return "unknown input event policy";
    if (p.inputStages == 2 && p.prefetchAt < p.drainAt)
      return "two-stage prefetch before previous E2 acknowledgement";
    if (p.writebackAt < p.drainAt || p.writebackAt < p.writebackWaitAt)
      return "writeback before E2 completion or E3 descriptor release";
  } else if (p.prefetchAt || p.writebackAt || p.writebackWaitAt ||
             p.inputStages != 2 || p.accGroups != 1 || p.interleaveCD ||
             p.inputEvents != "split" || p.accHandoff || p.lastUse) {
    return "incomplete independent schedule configuration";
  }
  if (p.deferDrain && (p.eventConsumer != "rvv" || l.panels() != 1))
    return "deferred drain requires single-panel RVV event consumption";
  if (p.inter() && !p.vectorC() &&
      (!p.m || !p.n || (p.m <= p.tm && p.n <= p.tn)))
    return "cross-tile pipeline requires multiple output tiles";
  if (!p.inter() || !p.k) {
    if (p.inputsFirst || p.retireAt != 1)
      return "cross-tile issue order requires an active first panel";
  } else if (p.retireAt < 1 ||
             p.retireAt > rows * cols * (p.tk / Target::mmaK)) {
    return "retire_at must refer to a first-panel MMA";
  }
  if (p.resident && (!p.m || !p.n || !p.k || l.panels() > l.inputSlots()))
    return p.order == "nm" ? "resident B generations exceed input slots"
                           : "resident A generations exceed input slots";
  if (!p.m || !p.n)
    return p.program.empty() ? "" : "nonempty program for an empty output";

  // Each descriptor indexes padded blocks in a 254 MiB DDR window. Check
  // products by division before multiplying untrusted dimensions. Within
  // this bound a 4096-row slice and its index both fit 16-bit coordinates.
  auto fits = [](int64_t x, int64_t y, int64_t bytes) {
    return !y || x <= Target::workspaceBytes / bytes / y;
  };
  int64_t m = llvm::divideCeil(p.m, p.tm), n = llvm::divideCeil(p.n, p.tn);
  if (!fits(m, n, l.cdBytes()) || !fits(m, l.panels(), l.aBytes()) ||
      !fits(n, l.panels(), l.bBytes()))
    return "packed DMA tensor exceeds DDR addressing window";
  // A, B, C and D are simultaneous, disjoint snapshots even for C += A * B.
  if (l.packedBytes() > Target::workspaceBytes)
    return "packed DMA buffers together exceed DDR workspace";

  llvm::SmallVector<std::pair<int64_t, int64_t>> ranges;
  auto allocate = [&](int64_t addr, int64_t bytes) {
    int64_t end = addr + bytes;
    if (addr % 32 || bytes % 32 || addr < Target::engineBase ||
        end > Target::engineBase + Target::numBanks * Target::bankSize ||
        addr / Target::bankSize != (end - 1) / Target::bankSize)
      return false;
    for (auto [begin, limit] : ranges)
      if (addr < limit && begin < end)
        return false;
    ranges.emplace_back(addr, end);
    return true;
  };
  for (int64_t s = 0; s < l.cSlots(); ++s)
    if (!allocate(l.c(s), l.cdBytes()))
      return "SPM output allocation overlaps or crosses a bank";
  for (int64_t s = 0; s < l.outputSlots(); ++s)
    if (!allocate(l.d(s), l.cdBytes()))
      return "SPM output allocation overlaps or crosses a bank";
  if (p.vectorAdd() && !allocate(l.product(), l.cdBytes()))
    return "SPM product allocation overlaps or crosses a bank";
  for (int64_t s = 0; s < l.inputSlots(); ++s)
    if (!allocate(l.a(s), l.aBytes()) || !allocate(l.b(s), l.bBytes()))
      return "SPM input allocation overlaps or crosses a bank";
  if (p.pinFirstA && !allocate(l.pinnedA(), l.aBytes()))
    return "pinned A allocation overlaps or crosses a bank";
  return {};
}

struct Slot {
  int64_t version = -1;
  // One bit per 16 x 32 input load in this generation.
  uint64_t loaded = 0;
  bool pending = false;
  bool borrowed = false;
};
struct Operand {
  int64_t role = -1, index = -1, step = -1;
  unsigned readers = 0;
};
// A released M register retains its bits. Keep the identity of its last
// physical load independently of the logical reader owner, so a later
// tile can request reuse only when those bits are the exact B slice.
struct Payload {
  int64_t role = -1, coordinate = -1, index = -1, physicalK = -1;
};
struct Accumulator {
  int64_t next = 0;
  bool seeded = false, stored = false;
};
struct Event {
  bool bound = false;
  unsigned arrivals = 0;
};

struct TileVerifier {
  const BDLPlan &p;
  Layout l;
  MatrixSchedule schedule;
  const int64_t rows, cols, steps;
  bool first;
  // On later stripe heads A[0] is the retained input instead of B.
  bool reusePinnedA = false;
  std::array<Slot, 2> input[2];
  int64_t nextPanel[2] = {};
  Operand m[Target::mRegs];
  Accumulator acc[Target::accRegs];
  Event events[4];
  bool busy[4] = {};
  bool seedReady = false, outputReady = false, written = false;
  bool vectorBusy = false, activated = false;
  int64_t stored = 0;
  // The selected consumer port must be clear and acknowledged by E6
  // before it can be rebound. No other issues can split this handshake.
  StringRef required;
  int64_t port = -1;

  TileVerifier(const BDLPlan &p, const TileVerifier *previous = nullptr)
      : p(p), l(p), schedule(matrixSchedule(p)), rows(p.tm / Target::mmaM),
        cols(p.tn / Target::mmaN), steps(p.tk / Target::mmaK),
        first(!previous) {
    if (previous) {
      int role = p.residentRole() == 'A' ? 0 : 1;
      input[role] = previous->input[role];
      for (Slot &slot : input[role])
        slot.loaded = 0;
    }
  }

  uint64_t loadMask(int64_t role) const {
    return (1ULL << (steps * (role == 0 ? rows : cols))) - 1;
  }

  bool reused(int64_t role) const {
    return (role == 0 && reusePinnedA) ||
           (p.resident && !first && "AB"[role] == p.residentRole());
  }

  std::string dma(const Instruction &i, int64_t offset) {
    int64_t desc = i.desc;
    if (desc < 0 || desc > 3 || i.role.size() != 1 ||
        i.role[0] != "ABCD"[desc] || (i.op == "dma.store") != (desc == 3))
      return "DMA descriptor role or direction mismatch";
    int64_t producer[] = {0, 0, p.inputEvents == "merged" ? 0 : 1, 3};
    if (i.id != producer[desc] || !events[i.id].bound)
      return "DMA must produce its single bound event";
    if (busy[desc])
      return "DMA descriptor reused while in flight";
    if (i.first != (p.resident && i.role[0] == p.residentRole()))
      return p.order == "nm" ? "conditional DMA requires resident B"
                             : "conditional DMA requires resident A";
    if (desc < 2) {
      if (i.panel < 0 || i.panel >= l.panels() ||
          i.panel + offset >= l.panels())
        return "DMA input panel outside packed DDR";
      int64_t panel = i.panel + offset;
      if (panel != nextPanel[desc]++)
        return "DMA skips or repeats a logical panel";
      bool leading = desc == (p.bFirst ? 1 : 0);
      if (!p.pipeline.empty() && nextPanel[1 - desc] != panel + !leading)
        return "input DMA sequence disagrees with b_first";
      if (p.inter() && !panel && busy[2] == p.inputsFirst)
        return "C and input DMA sequence disagrees with inputs_first";
      if (p.pipeline == "inter" && panel) {
        for (int role = 0; role < 2; ++role) {
          const auto &prior = input[role][(panel - 1) % p.depth];
          if (prior.version != panel - 1 || prior.loaded != loadMask(role) ||
              prior.borrowed || prior.pending)
            return "inter-only pipeline prefetched a K panel before drain";
        }
      }
      int64_t s = panel % p.depth;
      if (i.addr != (desc ? l.b(s) : l.a(s)))
        return "DMA address outside assigned SPM slot";
      Slot &slot = input[desc][s];
      if (reused(desc)) {
        if (slot.version != panel || slot.pending || slot.borrowed)
          return "resident input unavailable for next tile";
        return {};
      }
      if (slot.pending || slot.borrowed ||
          (slot.version >= 0 && slot.loaded != loadMask(desc)))
        return "SPM overwrite before all readers completed";
      slot = {panel, 0, true, false};
    } else {
      if (i.panel != 0 || i.addr != (desc == 2 ? l.c() : l.d()))
        return "wrong C/D DMA address or panel";
      if (desc == 2 && seedReady)
        return "C DMA would overwrite the seed";
      if (desc == 3 &&
          (!outputReady || vectorBusy || p.relu != activated || written))
        return "D DMA before RVM/RVV completion or duplicate writeback";
    }
    busy[desc] = true;
    ++events[i.id].arrivals;
    return {};
  }

  void acknowledge(int64_t id) {
    if (id == 0) {
      busy[0] = busy[1] = false;
      for (auto &operand : input)
        for (Slot &slot : operand)
          slot.pending = false;
    }
    if (id == 1 || (id == 0 && p.inputEvents == "merged")) {
      busy[2] = false;
      seedReady = true;
    } else if (id == 2) {
      outputReady = stored == rows * cols;
    } else if (id == 3) {
      busy[3] = false;
      written = true;
    }
    // Only the explicitly selected, sole-RVM-reader schedule relies on
    // m.wfe draining earlier reads followed by an ordered scalar observation.
    if (id == 2 || (id == 0 && p.mode == "merge-ab-drain"))
      for (auto &operand : input)
        for (Slot &slot : operand)
          slot.borrowed = false;
  }

  std::string event(const Instruction &i) {
    if (i.id < 0 || i.id >= 4)
      return "event outside allocated event set";
    Event &e = events[i.id];
    if (i.op == "event.bind") {
      if (e.bound)
        return "event rebound before clear, acknowledgement and unbind";
      e.bound = true;
      return {};
    }
    if (!e.bound)
      return "use of unbound event";
    if (i.op == "rvm.arrive") {
      if (i.id != 2 || e.arrivals)
        return "invalid RVM drain event";
      ++e.arrivals;
      if (p.deferDrain) {
        // A deferred arrival must cover every store, even on the final
        // tile. No further matrix operations can enter this generation.
        if (stored != rows * cols)
          return "deferred drain before all matrix stores";
        return {};
      }
      required = "event.wait";
      port = i.id;
    } else if (i.op == "event.wait") {
      // Producers are issued before their only waiter. DMA never waits on
      // the RVM, so backpressure cannot create a wait cycle at any positive
      // queue capacity. A future arrival cannot unblock a stalled E6.
      if (i.first != (i.id == 0 && p.resident) || i.count <= 0 || !e.arrivals ||
          i.count - (i.first && (!first || reusePinnedA)) != e.arrivals)
        return "incorrect event arrival count or queue deadlock";
      if (i.id == 0) {
        if (p.inputEvents == "merged" && (!busy[2] || i.count != 3))
          return "merged input event must cover A, B and C";
        if (busy[0] == reused(0) || busy[1] == reused(1) ||
            nextPanel[0] != nextPanel[1])
          return "incomplete A/B event";
      }
      required = "event.clear";
      port = i.id;
    } else if (required.empty()) {
      return "event clear, acknowledgement or unbind without a wait";
    } else if (i.op == "event.clear") {
      required = "event.ack";
    } else if (i.op == "event.ack") {
      acknowledge(i.id);
      required = "event.unbind";
    } else if (i.op == "event.unbind") {
      e = {};
      required = {};
      port = -1;
    } else {
      return "invalid event issue";
    }
    return {};
  }

  std::string memory(const Instruction &i) {
    bool store = i.op == "rvm.store";
    bool cd = i.role == "C" || i.role == "D";
    if (store != (i.role == "D") || (!cd && i.role != "A" && i.role != "B"))
      return "invalid RVM memory role";
    if (i.first && (!p.retainB || store || i.role != "B"))
      return "conditional RVM load requires retained first-step B";
    if (i.addr < Target::engineBase ||
        i.addr >= Target::engineBase + Target::numBanks * Target::bankSize ||
        i.addr % 32 || i.stride != (cd ? 4 * p.tn : p.tk))
      return "RVM address, alignment or stride outside SPM layout";
    int64_t end = i.addr + (Target::mmaM - 1) * i.stride +
                  (cd ? 4 * Target::mmaN : Target::mmaK);
    if (i.addr / Target::pageSize != (end - 1) / Target::pageSize)
      return "RVM access crosses a page";

    if (cd) {
      if (i.reg < Target::mRegs || i.reg >= Target::mRegs + rows * cols)
        return "Acc register outside output tile";
      int64_t index = i.reg - Target::mRegs;
      int64_t offset =
          (index / cols * Target::mmaM * p.tn + index % cols * Target::mmaN) *
          4;
      if (i.addr != (store ? l.d() : l.c()) + offset)
        return "Acc address does not match its output microtile";
      Accumulator &a = acc[index];
      if (store) {
        if (!a.seeded || a.stored || a.next != steps * l.panels())
          return "Acc store before all K steps or duplicate store";
        a.stored = true;
        ++stored;
      } else {
        if (!seedReady || a.seeded)
          return "Acc seed before C completion or duplicate seed";
        a.seeded = true;
      }
      return {};
    }

    if (i.reg < 0 || i.reg >= Target::mRegs)
      return "M register outside allocation";
    if (m[i.reg].readers)
      return "M register overwritten with live MMA readers";
    int64_t role = i.role == "A" ? 0 : 1;
    for (int64_t s = 0; s < p.depth; ++s) {
      int64_t offset = i.addr - (role ? l.b(s) : l.a(s));
      if (offset < 0 || offset >= (role ? l.bBytes() : l.aBytes()))
        continue;
      Slot &slot = input[role][s];
      if (slot.pending || slot.version < 0)
        return "RVM load before DMA completion";
      int64_t index = offset / p.tk / Target::mmaM;
      int64_t step = offset % p.tk / Target::mmaK;
      if (i.first != (p.retainB && role == 1 && step == 0))
        return "retained B must explicitly mark exactly its first K load";
      int64_t group = step % p.groups;
      if (!role && schedule == MatrixSchedule::ColumnPairs)
        group = step % 2;
      if (!role && schedule == MatrixSchedule::Handoff)
        group = deferredKSteps(p) == 2 ? (step + 1) % 2 : step == 0;
      if (offset / p.tk % Target::mmaM ||
          i.reg != group * (rows + cols) + (role ? rows : 0) + index)
        return "RVM load violates register group or row assignment";
      uint64_t mask = 1ULL << (index * steps + step);
      if (slot.loaded & mask)
        return "duplicate RVM input load";
      slot.loaded |= mask;
      slot.borrowed = true;
      m[i.reg] = {role, index, slot.version * steps + step,
                  (1U << (role ? rows : cols)) - 1};
      return {};
    }
    return "RVM input address outside assigned slots";
  }

  std::string multiply(const Instruction &i) {
    if (i.lhs < 0 || i.lhs >= Target::mRegs || i.rhs < 0 ||
        i.rhs >= Target::mRegs)
      return "MMA operand outside M register file";
    Operand &a = m[i.lhs], &b = m[i.rhs];
    if (a.role != 0 || b.role != 1 || a.step != b.step ||
        i.reg != Target::mRegs + a.index * cols + b.index)
      return "MMA role, K step or destination mismatch";
    Accumulator &out = acc[i.reg - Target::mRegs];
    if (!out.seeded || out.stored || out.next != a.step ||
        !(a.readers & (1U << b.index)) || !(b.readers & (1U << a.index)))
      return "MMA violates Acc K order or operand lifetime";
    ++out.next;
    a.readers &= ~(1U << b.index);
    b.readers &= ~(1U << a.index);
    return {};
  }

  std::string issue(const Instruction &i, int64_t offset) {
    if (!required.empty() && (i.op != required || i.id != port))
      return "incomplete event handshake, expected " + required.str();
    if (written && i.op != "event.unbind")
      return "extra issue after final writeback";
    if (i.op == "dma.load" || i.op == "dma.store")
      return dma(i, offset);
    if (StringRef(i.op).starts_with("event.") || i.op == "rvm.arrive")
      return event(i);
    if (i.op == "rvm.load" || i.op == "rvm.store")
      return memory(i);
    if (i.op == "rvm.mma")
      return multiply(i);
    if (i.op == "rvv.relu") {
      if (!p.relu || !outputReady || vectorBusy || activated ||
          i.addr != l.d() || i.count != p.tm * p.tn)
        return "RVV ReLU needs the complete drained RVM result";
      vectorBusy = true;
      return {};
    }
    if (i.op == "rvv.fence" && vectorBusy) {
      vectorBusy = false;
      activated = true;
      return {};
    }
    return "unexpected or misplaced issue";
  }

  // State invariant at a steady-state backedge. The next panel is in
  // flight in its assigned slot. In a two-slot plan the preceding panel may
  // still have outstanding RVM reads, discharged by the next merged wait.
  // No other work or register readers carry over to the following pair.
  bool atBackedge(int64_t panel) const {
    if (!seedReady || stored || vectorBusy || activated || port != -1 ||
        !events[0].bound || events[0].arrivals != 2 || !busy[0] || !busy[1] ||
        busy[2] || busy[3] || events[1].bound || events[2].bound ||
        events[3].bound)
      return false;
    for (int64_t role = 0; role < 2; ++role) {
      const auto &next = input[role][panel % p.depth];
      const auto &last = input[role][1 - panel % p.depth];
      if (next.version != panel || !next.pending || next.loaded ||
          next.borrowed)
        return false;
      if (p.depth == 2 && (last.version != panel - 1 || last.pending ||
                           last.loaded != loadMask(role) ||
                           last.borrowed != (p.mode == "merge-ab-drain")))
        return false;
    }
    for (const Operand &reg : m)
      if (reg.readers)
        return false;
    for (int64_t r = 0; r < rows * cols; ++r)
      if (!acc[r].seeded || acc[r].next != panel * steps)
        return false;
    return true;
  }

  // Check one compact K loop. A cross-tile plan peels panel zero to
  // retire the preceding output once, so the loop starts at panel one.
  std::string repeat(size_t &pc) {
    int64_t start = p.inter() ? 1 : 0;
    int64_t count = p.program[pc].count;
    if (!required.empty() || count < 1 || count != (l.panels() - 1 - start) / 2)
      return "invalid steady-state loop extent or nesting";
    if (nextPanel[0] != start + 1 || nextPanel[1] != start + 1)
      return "steady state requires the first panel on entry";
    size_t begin = pc + 1;
    for (int64_t iteration = 0; iteration < std::min<int64_t>(2, count);
         ++iteration) {
      for (pc = begin; pc < p.program.size(); ++pc) {
        const Instruction &i = p.program[pc];
        if (i.op == "repeat.end")
          break;
        if (std::string error = issue(i, 2 * iteration); !error.empty())
          return "issue " + std::to_string(pc) + " (" + i.op + "): " + error;
      }
      if (pc == p.program.size())
        return "missing steady-state loop end";
      int64_t panel = start + 2 * (iteration + 1);
      if (nextPanel[0] != panel + 1 || nextPanel[1] != nextPanel[0])
        return "steady state failed to advance by two panels";
      if (!atBackedge(panel))
        return "steady-state backedge has outstanding work or incomplete panel";
    }
    // The first pair establishes the invariant. The second proves the
    // inductive step, including reuse of both slots. Remaining iterations
    // differ only by an even panel offset. No guards can occur in the loop
    // and resident input is impossible with more than two panels.
    if (count > 2) {
      int64_t panel = start + 2 * count;
      for (int64_t role = 0; role < 2; ++role) {
        nextPanel[role] = panel + 1;
        for (int64_t s = 0; s < p.depth; ++s)
          input[role][s].version = panel - (s != panel % p.depth);
      }
      for (int64_t r = 0; r < rows * cols; ++r)
        acc[r].next = panel * steps;
    }
    return {};
  }

  std::string run() {
    if (p.program.empty() || p.program[0].op != "rvm.config")
      return "expected initial RVM configuration";
    bool repeated = false;
    for (size_t pc = 1; pc < p.program.size(); ++pc) {
      const Instruction &i = p.program[pc];
      if (i.op == "repeat.begin") {
        if (repeated)
          return "invalid steady-state loop extent or nesting";
        repeated = true;
        if (auto error = repeat(pc); !error.empty())
          return error;
        continue;
      }
      if (i.op == "repeat.end")
        return "unmatched steady-state loop end";
      if (std::string error = issue(i, 0); !error.empty())
        return "issue " + std::to_string(pc) + " (" + i.op + "): " + error;
    }
    return finish(true);
  }

  // Check the incoming C transfer, first A/B panel and retained input.
  // WaveVerifier tracks D(t-1) and its potentially outstanding E2 separately.
  bool prefetched() const {
    bool merged = p.inputEvents == "merged";
    if (!busy[2] || events[1].arrivals != (merged ? 0u : 1u))
      return false;
    if (!l.panels())
      return !events[0].bound;
    return nextPanel[0] == 1 && nextPanel[1] == 1 &&
           events[0].arrivals == 2u - reused(0) - reused(1) + merged;
  }

  std::string finish(bool final) const {
    if (!outputReady || written != final || !required.empty() || vectorBusy)
      return "return before final DMA completion or event unbind";
    for (int64_t i = 0; i < 4; ++i)
      if (busy[i] || events[i].bound)
        return "return with in-flight descriptor or bound event";
    for (const auto &operand : input)
      for (const Slot &slot : operand)
        if (slot.pending || slot.borrowed)
          return "return before all slot readers completed";
    for (const Operand &reg : m)
      if (reg.readers)
        return "return with live M register";
    return {};
  }
};

// The three adjacent logical tiles share one physical issuer. Commands for
// the next tile may only reserve E0/E1 and their descriptors after the last
// corresponding acknowledgement. Commands for the preceding tile own E3.
// A guard cannot straddle a wait/clear/ack/unbind or a K loop, so only one
// consumer port is ever active. Addresses below are relative to each tile;
// both physical parities have already passed the layout and page checks.
struct WaveVerifier {
  const BDLPlan &p;
  TileVerifier &current, &next;
  TileVerifier previous;
  bool initial, final;

  WaveVerifier(const BDLPlan &p, TileVerifier &current, TileVerifier &next,
               bool initial, bool final)
      : p(p), current(current), next(next), previous(p), initial(initial),
        final(final) {
    // Reconstruct the proven state on the preceding backedge. E2 protects
    // both input slots and the D stores until its consumer acknowledges it.
    previous.outputReady = !initial && !p.deferDrain;
    if (!initial && p.deferDrain) {
      previous.stored = previous.rows * previous.cols;
      previous.events[2] = {true, 1};
    }
  }

  std::string handoff() {
    if (!initial && previous.events[2].bound)
      return "next tile reuses slots before the previous E2 unbind";
    auto panels = current.l.panels();
    if (!current.seedReady || current.stored ||
        current.nextPanel[0] != panels || current.nextPanel[1] != panels ||
        current.events[0].bound || current.events[1].bound || current.busy[0] ||
        current.busy[1] || current.busy[2])
      return "next tile prefetch before releasing input events and descriptors";
    // C(t+1) and D(t-1) always use opposite slots to C(t) and D(t).
    // A/B panel k uses (t*P+k)%2; in current-tile coordinates the next
    // tile's first panel therefore targets P%2. The one-panel exception
    // for a resident input uses stripe parity: same data within the stripe
    // (no DMA), and a distinct slot across the stripe boundary.
    if (panels >= 2)
      for (int role = 0; role < 2; ++role) {
        const Slot &reuse = current.input[role][panels % 2];
        if (reuse.version != panels - 2 || reuse.pending || reuse.borrowed ||
            reuse.loaded != current.loadMask(role))
          return "cross-tile SPM overwrite before all readers completed";
      }
    if (!next.first && p.resident) {
      int role = p.residentRole() == 'A' ? 0 : 1;
      for (int k = 0; k < panels; ++k) {
        const Slot &retained = current.input[role][k];
        if (retained.version != k || retained.pending)
          return "resident panel lost before next tile";
        // Shared reads can overlap. Each E2 covers only its own prefix
        // of the read stream. Replacing the input requires a full handoff.
        next.input[role][k].version = k;
      }
    }
    return {};
  }

  std::string run() {
    bool configured = !initial, repeated = false;
    std::optional<int64_t> guard;
    TileVerifier *target = &current;
    for (size_t pc = 0; pc < p.program.size(); ++pc) {
      const Instruction &i = p.program[pc];
      StringRef op = i.op;
      if (op == "tile.begin") {
        if (guard || i.delta < -1 || i.delta > 2 || !current.required.empty())
          return "invalid or nested tile guard";
        guard = i.delta;
        switch (i.delta) {
        case 0:
          target = initial ? &current : nullptr;
          break;
        case 1:
          target = final ? nullptr : &next;
          if (target)
            if (auto error = handoff(); !error.empty())
              return error;
          break;
        case -1:
          target = initial ? nullptr : &previous;
          if (target && !current.seedReady)
            return "previous writeback before current tile computation";
          break;
        case 2:
          target = final ? &current : nullptr;
          if (target && !previous.written)
            return "final tile needs the previous D descriptor and E3 released";
          break;
        }
        continue;
      }
      if (op == "tile.end") {
        if (!guard ||
            (target && (!target->required.empty() || target->vectorBusy)))
          return "unmatched tile guard or interrupted handshake";
        guard.reset();
        target = &current;
        continue;
      }
      if (op == "repeat.begin") {
        if (guard || repeated || !configured || next.busy[2] ||
            (!initial && !previous.written))
          return "invalid cross-tile steady-state loop";
        repeated = true;
        if (auto error = current.repeat(pc); !error.empty())
          return error;
        continue;
      }
      if (op == "repeat.end")
        return "unmatched steady-state loop end";
      if (!target)
        continue;
      if (!configured) {
        if (guard != 0 || op != "rvm.config")
          return "expected initial RVM configuration in tile prologue";
        configured = true;
        continue;
      }
      if (guard == 0 || guard == 1) {
        if (!((op == "event.bind" && (i.id == 0 || i.id == 1)) ||
              (op == "dma.load" && i.panel == 0)))
          return "tile prefetch must contain only C and first A/B producers";
      } else if (guard == -1 || guard == 2) {
        bool deferredWait = p.deferDrain && i.id == 2 &&
                            op.starts_with("event.") && op != "event.bind";
        if (!(deferredWait || (op.starts_with("event.") && i.id == 3) ||
              op == "dma.store" || op == "rvv.relu" || op == "rvv.fence"))
          return "tile writeback must contain only the D epilogue";
        if (guard == -1 && p.k) {
          // The deferred protocol allows independent matrix work but no
          // DMA submission between an RVM arrival and its acknowledgement.
          // The previous tile's verifier cannot see the current tile's E2.
          if (p.deferDrain && op == "dma.store" && current.events[2].arrivals)
            return "DMA before deferred E2 acknowledgement";
          // Verify the specified interleaving point independently of
          // the order in which the microkernel visits Acc registers.
          int64_t issued = 0;
          for (const Accumulator &acc : current.acc)
            issued += acc.next;
          bool submit = deferredWait || op == "event.bind" ||
                        op == "dma.store" || op.starts_with("rvv.");
          int64_t panel = current.rows * current.cols * current.steps;
          if (issued != (submit ? p.retireAt : panel))
            return "previous writeback disagrees with retire_at or panel end";
        }
      } else if (op == "dma.store" || op.starts_with("rvv.") ||
                 (op.starts_with("event.") && i.id == 3) ||
                 (op == "dma.load" && i.panel == 0)) {
        return "missing guard for cross-tile DMA or postprocessing";
      }
      if (p.deferDrain && !guard && i.id == 2 && op.starts_with("event.")) {
        if (op != "event.bind")
          return "deferred E2 consumption needs a previous or final tile guard";
        if (previous.events[2].bound || current.outputReady)
          return "E2 rebound before release or after completion";
      }
      if (auto error = target->issue(i, 0); !error.empty())
        return "issue " + std::to_string(pc) + " (" + i.op + "): " + error;
    }
    if (guard)
      return "missing tile.end";
    if (!initial)
      if (auto error = previous.finish(true); !error.empty())
        return "previous tile: " + error;
    if (!final && !next.prefetched())
      return "missing next tile prefetch";
    if (!final && p.deferDrain) {
      // Only this completed sequence of issues can cross the backedge.
      // Check all other exit invariants on a copy after projecting the
      // mandatory next-tile acknowledgement. No slot is released here.
      if (!current.events[2].bound || current.events[2].arrivals != 1 ||
          current.outputReady || current.stored != current.rows * current.cols)
        return "missing outstanding E2 on deferred drain backedge";
      TileVerifier projected = current;
      projected.acknowledge(2);
      projected.events[2] = {};
      return projected.finish(false);
    }
    return current.finish(final);
  }
};

std::string verifyWave(const BDLPlan &p) {
  Layout l(p);
  // Check first/interior/last iterations within a stripe and both sides
  // of a stripe change. The guarded program cannot observe any other
  // coordinate property. Address rotations are bijections of slot pairs;
  // handoff() proves their only cross-iteration alias by relative parity.
  int64_t inner = std::min<int64_t>(l.innerTiles(), 3);
  int64_t outer = std::min<int64_t>(l.outerTiles(), 3);
  std::optional<TileVerifier> current(std::in_place, p);
  for (int64_t t = 0; t < inner * outer; ++t) {
    TileVerifier next(p);
    next.first = (t + 1) % inner == 0;
    WaveVerifier wave(p, *current, next, t == 0, t + 1 == inner * outer);
    if (auto error = wave.run(); !error.empty())
      return "cross-tile verification: " + error;
    current.emplace(std::move(next));
  }
  return {};
}

// The independent single-panel schedule carries four logical tiles across
// the issuer, from E3(t-2) through the prefetch of t+1. Interpret each
// iteration so stripe boundaries, input rotation and Acc parity need not
// have the same period. TileVerifier proves each logical tile's K order
// and local lifetimes. This layer proves ownership of the shared resources.
struct IndependentVerifier {
  const BDLPlan &p;
  Layout l;
  MatrixSchedule schedule;
  const int64_t accs, mmas, bodyMMAs, tiles, inner;
  std::optional<TileVerifier> live[4];
  // A descriptor has exactly one event role. Exclusivity of that event
  // through unbind plus the per-tile busy check proves descriptor ownership.
  int64_t bound[4] = {-1, -1, -1, -1};
  int64_t accOwner[Target::accRegs];
  int64_t mOwner[Target::mRegs];
  Payload payload[Target::mRegs];
  unsigned reloads = 0;
  int64_t lastReader[3][3];
  int64_t drained = -1, written = -1, handshake = -1;
  bool configured = false, pinnedReady = false;
  int64_t t = 0, issued = 0, seeded = 0, pair = -1, pendingStore = -1;
  std::optional<int64_t> guard;

  explicit IndependentVerifier(const BDLPlan &p)
      : p(p), l(p), schedule(matrixSchedule(p)),
        accs((p.tm / Target::mmaM) * (p.tn / Target::mmaN)),
        mmas(accs * (p.tk / Target::mmaK)),
        bodyMMAs(mmas - deferredKSteps(p) * accs), tiles(l.tiles()),
        inner(l.innerTiles()) {
    std::fill_n(accOwner, Target::accRegs, -1);
    std::fill_n(mOwner, Target::mRegs, -1);
    for (auto &role : lastReader)
      std::fill_n(role, 3, -1);
  }

  TileVerifier &tile(int64_t index) { return *live[index % 4]; }

  void begin(int64_t index) {
    auto &state = live[index % 4].emplace(p);
    state.first = index % inner == 0;
    state.reusePinnedA = p.pinFirstA && index != 0 && state.first;
  }

  // Reserve the whole generation until its own E2. A later tile can
  // share a resident operand, but its reads must extend that reservation.
  std::string input(const Instruction &i, int64_t owner) {
    if (i.desc < 0 || i.desc > 2)
      return "invalid input descriptor";
    // The dedicated A slot is written exactly once, outside the rotating
    // slots. Only the first tile's E0 can publish it to all later stripes.
    if (p.pinFirstA && i.desc == 0 && tile(owner).first) {
      if (i.addr != l.a(0) || l.address(i, owner, owner / inner) != l.pinnedA())
        return "first M tile does not target pinned A";
      if (owner) {
        if (!pinnedReady)
          return "pinned A reused before its initial E0 acknowledgement";
        tile(owner).input[0][0].version = 0;
      }
      return {};
    }
    bool resident = p.resident && "ABC"[i.desc] == p.residentRole();
    int64_t slot = (resident ? owner / inner : owner) % p.inputStages;
    auto &last = lastReader[i.desc][slot];
    if (resident && !tile(owner).first) {
      if (last != owner - 1)
        return "missing resident input generation";
      tile(owner).input[i.desc][0].version = 0;
    } else if (last > drained) {
      return "SPM overwrite before the last reader's E2 acknowledgement";
    }
    last = owner;
    return {};
  }

  // Check the logical register first (via TileVerifier) before applying
  // the physical Acc group offset. WAR ordering is local to the RVM.
  std::string accumulator(const Instruction &i, int64_t owner) {
    int64_t reg = l.reg(i, owner) - Target::mRegs;
    if (reg < 0 || reg >= Target::accRegs)
      return "physical Acc outside register file";
    auto &liveOwner = accOwner[reg];
    if (i.op == "rvm.load") {
      if (liveOwner != -1)
        return "Acc overwritten before preceding store";
      if (t && schedule != MatrixSchedule::Handoff &&
          (p.interleaveCD || seeded < p.accHandoff) && pair != i.reg)
        return "C seed must follow its paired D store";
      if (p.accHandoff && schedule != MatrixSchedule::Handoff) {
        if (seeded < p.accHandoff && issued)
          return "missing leading C seed before handoff MMAs";
        if (seeded >= p.accHandoff &&
            (issued != p.accHandoff || (t && !tile(t - 1).events[2].arrivals)))
          return "remaining C seeds require the handoff prefix and E2 arrival";
      }
      bool waitBeforeC = p.interleaveCD || p.inputEvents == "merged";
      if (tile(owner).events[0].bound != !waitBeforeC)
        return "C seed disagrees with input event placement";
      pair = -1;
      ++seeded;
      liveOwner = owner;
    } else if (liveOwner != owner) {
      return "wrong physical Acc generation";
    } else if (i.op == "rvm.store") {
      if (owner - l.outputSlots() > written)
        return "D slot overwritten before E3 completion";
      if (owner != t && schedule != MatrixSchedule::Handoff &&
          (p.interleaveCD || seeded < p.accHandoff))
        pair = i.reg;
      liveOwner = -1;
    }
    return {};
  }

  bool matchesPayload(int64_t reg, int64_t owner, const Operand &value) const {
    const auto &bits = payload[reg];
    int64_t coordinate = value.role ? owner / inner : owner;
    return bits.role == value.role && bits.coordinate == coordinate &&
           bits.index == value.index &&
           bits.physicalK == l.physicalK(owner, value.step);
  }

  // Each tile tracks the exact reader masks of its M values. Deferred K
  // steps can remain in these physical registers across the backedge.
  // Only its final MMA reader releases a register for a subsequent load
  // or an explicit, verified transfer of the existing B payload.
  std::string operands(const Instruction &i, int64_t owner) {
    if (i.op == "rvm.load") {
      if (mOwner[i.reg] != -1)
        return "physical M register overwritten with outstanding readers";
      const auto &value = tile(owner).m[i.reg];
      bool inherited = i.first && !tile(owner).first;
      if (inherited) {
        if (!p.retainB || value.role != 1 || value.step != 0 ||
            !matchesPayload(i.reg, owner, value))
          return "retained B does not match the register's physical payload";
      } else {
        // Every actual M write replaces the previous payload, including
        // an A load into a register that formerly held B.
        payload[i.reg] = {value.role, value.role ? owner / inner : owner,
                          value.index, l.physicalK(owner, value.step)};
      }
      if (p.kOrder == "alternating") {
        int64_t phase = value.role ? owner / inner : owner;
        int64_t base = value.role ? l.b(phase % p.inputStages)
                                  : l.a(phase % p.inputStages);
        if (!value.role && p.pinFirstA && owner % inner == 0)
          base = l.pinnedA();
        int64_t width = value.role ? Target::mmaN : Target::mmaM;
        int64_t expected = base + value.index * width * p.tk +
                           l.physicalK(owner, value.step) * Target::mmaK;
        if (l.address(i, owner, owner / inner) != expected)
          return "physical M address disagrees with the K traversal";
      }
      mOwner[i.reg] = owner;
      reloads &= ~(1u << i.reg);
    } else {
      // Handoff may issue independent columns before a pending reload.
      // Its reader masks and owners still protect every operand, and
      // the backedge requires all deferred reloads to be complete.
      if (reloads && schedule != MatrixSchedule::Handoff)
        return "missing next operand load after last MMA reader";
      for (auto reg : {i.lhs, i.rhs}) {
        if (mOwner[reg] != owner)
          return "wrong physical M register generation";
        const auto &value = tile(owner).m[reg];
        if (!matchesPayload(reg, owner, value))
          return "MMA operand does not match its physical K payload";
        if (!value.readers) {
          mOwner[reg] = -1;
          if (p.lastUse && value.step + 1 < tile(owner).steps) {
            const auto &state = tile(owner);
            int64_t next = value.role ? state.rows + value.index : value.index;
            bool twoStep = deferredKSteps(p) == 2;
            if (!value.role && twoStep)
              next += ((value.step + 2) % 2) * (state.rows + state.cols);
            // With two A groups a successor can already be live while
            // the prior group's final reader is being submitted. Require
            // a reload only when that exact successor is still absent.
            const auto &successor = state.m[next];
            if (!twoStep || mOwner[next] != owner ||
                successor.role != value.role ||
                successor.index != value.index ||
                successor.step != value.step + 1)
              reloads |= 1u << next;
          }
        }
      }
    }
    return {};
  }

  // A backedge carries the complete deferred suffix. The two-step
  // policy holds both A groups and the first deferred B, with every
  // reader still outstanding. No new generation may enter either file.
  std::string handoffEdge() {
    const auto &state = tile(t);
    int64_t deferred = deferredKSteps(p);
    int64_t first = state.steps - deferred;
    for (int64_t j = 0; j < accs; ++j)
      if (accOwner[j] != t || !state.acc[j].seeded || state.acc[j].stored ||
          state.acc[j].next != first)
        return "missing Acc generation at handoff backedge";
    if (deferred != 2) {
      for (int64_t j = 0; j < state.rows + state.cols; ++j) {
        const auto &value = state.m[j];
        if (mOwner[j] != t || value.step != first)
          return "missing final M operand at handoff backedge";
        if (p.kOrder == "alternating") {
          bool b = j >= state.rows;
          int64_t index = b ? j - state.rows : j;
          unsigned readers = (1U << (b ? state.rows : state.cols)) - 1;
          if (value.role != b || value.index != index ||
              value.readers != readers || !matchesPayload(j, t, value))
            return "incomplete final physical operand at handoff backedge";
        }
      }
      if (p.kOrder == "alternating")
        for (int64_t j = state.rows + state.cols; j < Target::mRegs; ++j)
          if (mOwner[j] != -1 || state.m[j].readers)
            return "leading A readers remain at handoff backedge";
      return {};
    }
    unsigned expected = 0;
    auto exact = [&](int64_t reg, int64_t role, int64_t index, int64_t step,
                     unsigned readers) {
      expected |= 1u << reg;
      const auto &value = state.m[reg];
      return mOwner[reg] == t && value.role == role && value.index == index &&
             value.step == step && value.readers == readers;
    };
    for (int64_t step = first; step < state.steps; ++step)
      for (int64_t row = 0; row < state.rows; ++row) {
        int64_t reg = ((step + 1) % 2) * (state.rows + state.cols) + row;
        if (!exact(reg, 0, row, step, (1u << state.cols) - 1))
          return "missing deferred A operand at handoff backedge";
      }
    for (int64_t col = 0; col < state.cols; ++col)
      if (!exact(state.rows + col, 1, col, first, (1u << state.rows) - 1))
        return "missing deferred B operand at handoff backedge";
    for (int64_t reg = 0; reg < Target::mRegs; ++reg)
      if (!(expected & (1u << reg)) && mOwner[reg] != -1)
        return "unexpected M generation at handoff backedge";
    return {};
  }

  // Only the last B slice is reloaded while finishing the two-step
  // suffix. The tile-local proof checks its address and remaining readers.
  bool deferredOperand(const Instruction &i) const {
    if (deferredKSteps(p) != 2 || i.op != "rvm.load" || i.role != "B")
      return false;
    int64_t offset = i.addr - l.b(0);
    return offset >= 0 && offset < l.bBytes() &&
           offset % p.tk / Target::mmaK == p.tk / Target::mmaK - 1;
  }

  std::string issue(const Instruction &i) {
    StringRef op = i.op;
    bool bind = op == "event.bind";
    bool consume = op.starts_with("event.") && !bind;
    bool drain = (bind || op == "rvm.arrive") && i.id == 2;
    bool store = op == "rvm.store";
    bool mma = op == "rvm.mma";
    bool inputWait = consume && (i.id == 0 || i.id == 1);
    bool writeback = (bind && i.id == 3) || op == "dma.store";
    int64_t owner = t;
    if (pair != -1 && !(op == "rvm.load" && i.role == "C"))
      return "interrupted D store and C seed pair";
    if (pendingStore != -1 && (!store || i.reg != pendingStore))
      return "handoff MMA must be followed by its D store";
    if (!configured) {
      if (guard != 0)
        return "expected initial RVM configuration";
      if (op == "rvm.config") {
        // Accept the original config-first stream as well as the complete
        // first input group. Never split a group or cross the first wait.
        if (bound[0] != -1 && !tile(0).prefetched())
          return "RVM configuration interrupts initial DMA group";
        configured = true;
        return {};
      }
      if (!unrollOutputPair(l) || !(bind || op == "dma.load"))
        return "expected initial RVM configuration";
    }
    if (guard == 0 || guard == 1) {
      if (guard == 1) {
        if (issued != p.prefetchAt || tile(t).events[0].bound ||
            tile(t).events[1].bound)
          return "next tile prefetch disagrees with prefetch_at or input "
                 "release";
        owner = t + 1;
      }
      if (op == "dma.load") {
        if (auto error = input(i, owner); !error.empty())
          return error;
      } else if (!bind ||
                 (i.id != 0 && !(i.id == 1 && p.inputEvents == "split"))) {
        return "expected first-panel input producers";
      }
    } else if (guard == -2) {
      owner = t - 2;
      if (!(consume && i.id == 3) || issued != p.writebackWaitAt)
        return "E3 acknowledgement disagrees with writeback_wait_at";
    } else if (guard == -1) {
      owner = t - 1;
      if (p.accHandoff && (mma || store || drain || deferredOperand(i))) {
        if (schedule != MatrixSchedule::Handoff && tile(t).events[0].bound)
          return "handoff before current input acknowledgement";
        if (drain) {
          if (schedule == MatrixSchedule::Handoff) {
            if (tile(owner).stored != accs)
              return "E2 arrival before all handoff stores";
          } else if (issued != p.accHandoff || seeded != p.accHandoff)
            return "E2 arrival disagrees with acc_handoff";
        } else if (schedule != MatrixSchedule::Handoff) {
          if (issued || (store && pendingStore == -1))
            return "misplaced final MMA or D store at handoff";
          pendingStore = mma ? i.reg : -1;
        }
      } else if (p.interleaveCD && (store || drain)) {
        if (issued || (drain && seeded != accs))
          return "misplaced interleaved D store or E2 arrival";
      } else if (consume && i.id == 2) {
        if (issued != p.drainAt)
          return "E2 acknowledgement disagrees with drain_at";
      } else if (!writeback || issued != p.writebackAt) {
        return "previous D submission disagrees with writeback_at";
      }
    } else if (guard == 2) {
      if (issued < bodyMMAs)
        return "final epilogue before main MMA sequence";
      bool delay = schedule == MatrixSchedule::LateWriteback;
      if (written < t - 1 && (!delay || tile(t).stored == accs)) {
        if (!(consume && i.id == 3))
          return "missing previous E3 acknowledgement in epilogue";
        owner = t - 1;
      } else if (written < t - 1 && !(mma || store)) {
        return "final D stores must precede the delayed E3 acknowledgement";
      } else if (p.accHandoff &&
                 (mma || store || drain || deferredOperand(i))) {
        if (mma) {
          if (issued >= mmas)
            return "misplaced final MMA or store in handoff epilogue";
        } else if (deferredOperand(i)) {
          if (issued >= mmas)
            return "misplaced final operand in handoff epilogue";
        } else if (issued != mmas &&
                   !(store && schedule == MatrixSchedule::Handoff)) {
          return "misplaced final MMA or store in handoff epilogue";
        }
        // TileVerifier checks each stored Acc has all of its K updates.
        // Independent Acc columns can therefore drain before the final
        // MMA for a different column, as they do on the normal backedge.
      } else if (!(p.interleaveCD && (store || drain)) && !writeback &&
                 !(consume && (i.id == 2 || i.id == 3))) {
        return "invalid final epilogue";
      }
    } else if (store || drain) {
      if (p.interleaveCD || p.accHandoff || issued != mmas)
        return "misplaced current D store or E2 arrival";
    } else if (mma || (op == "rvm.load" && i.role != "C")) {
      bool overlap = schedule == MatrixSchedule::Handoff;
      if (p.accHandoff && t && !overlap && tile(t - 1).stored != accs)
        return "current operands before all handoff stores";
      // Handoff seeds each Acc after its old store and can preload K1
      // operands while other columns still compute K0. TileVerifier and
      // the physical owners prove those individual dependencies.
      // Other schedules keep their fixed leading seed prefix.
      int64_t need =
          p.accHandoff && (!mma || issued < p.accHandoff) ? p.accHandoff : accs;
      if (overlap)
        need = 0;
      if (seeded < need || tile(t).events[0].bound ||
          (mma && issued >= bodyMMAs) ||
          (p.interleaveCD && t && !issued && !tile(t - 1).events[2].arrivals))
        return "compute before inputs or interleaved E2 arrival";
    } else if (!inputWait && !(op == "rvm.load" && i.role == "C")) {
      return "unexpected unguarded independent issue";
    }

    if (handshake >= 0 && owner != handshake)
      return "interrupted event handshake";
    if (bind || consume || op == "rvm.arrive") {
      if (i.id < 0 || i.id >= 4)
        return "event outside allocated event set";
      if (bind) {
        if (bound[i.id] != -1)
          return "event rebound before preceding unbind";
        bound[i.id] = owner;
      } else if (bound[i.id] != owner) {
        return "wrong event generation or unbound event";
      }
    }
    auto &state = tile(owner);
    if (auto error = state.issue(i, 0); !error.empty())
      return error;
    // The base microtile passed the logical address check. A compact
    // second slot can still have a different page offset.
    if (store || op == "rvm.load") {
      int64_t addr = l.address(i, owner, owner / inner);
      if (p.pinFirstA && state.first && i.role == "A" &&
          addr - l.pinnedA() != i.addr - l.a(0))
        return "first M tile does not read pinned A";
      bool cd = store || i.role == "C";
      int64_t bytes = (Target::mmaM - 1) * i.stride +
                      (cd ? 4 * Target::mmaN : Target::mmaK);
      if (addr % Target::pageSize + bytes > Target::pageSize)
        return "rotated RVM access crosses a page";
    }
    if (op == "event.wait")
      handshake = owner;
    if (op == "event.unbind") {
      handshake = bound[i.id] = -1;
      if (p.pinFirstA && owner == 0 && i.id == 0)
        pinnedReady = true;
      if (i.id == 2 && ++drained != owner)
        return "out-of-order E2 completion";
      if (i.id == 3 && ++written != owner)
        return "out-of-order E3 completion";
    }
    if (mma || (op == "rvm.load" && i.role != "C"))
      if (auto error = operands(i, owner); !error.empty())
        return error;
    if (mma && owner == t)
      ++issued;
    if (store || mma || (op == "rvm.load" && i.role == "C"))
      return accumulator(i, owner);
    return {};
  }

  // Validate even the E3 path that never executes on a two-tile grid.
  // A single final guard makes the first E3 handshake unambiguously t-1.
  std::string checkGuards() const {
    unsigned tails = 0, delayed = 0;
    static constexpr StringRef ack[] = {"event.wait", "event.clear",
                                        "event.ack", "event.unbind"};
    for (auto [pc, i] : llvm::enumerate(p.program)) {
      if (i.op != "tile.begin")
        continue;
      if (pc + 1 == p.program.size() || p.program[pc + 1].op == "tile.end")
        return "empty tile guard";
      if (i.delta == 2)
        ++tails;
      if (i.delta != -2)
        continue;
      ++delayed;
      if (p.program.size() - pc < 6 || p.program[pc + 5].op != "tile.end")
        return "expected complete E3 handshake in tile -2";
      for (auto [index, op] : llvm::enumerate(ack)) {
        const auto &cmd = p.program[pc + index + 1];
        if (cmd.op != op || cmd.id != 3 ||
            (!index && (cmd.count != 1 || cmd.first)))
          return "invalid E3 handshake in tile -2";
      }
    }
    if (tails != 1 || delayed != 1)
      return "expected a single final guard and one delayed E3 handshake";
    return {};
  }

  std::string run() {
    if (auto error = checkGuards(); !error.empty())
      return error;
    begin(0);
    for (; t < tiles; ++t) {
      if (t + 1 < tiles)
        begin(t + 1);
      issued = seeded = 0;
      for (size_t pc = 0; pc < p.program.size(); ++pc) {
        const auto &i = p.program[pc];
        if (i.op == "tile.begin") {
          if (guard || handshake >= 0 || i.delta < -2 || i.delta > 2)
            return "invalid tile guard or interrupted handshake";
          guard = i.delta;
        } else if (i.op == "tile.end") {
          if (!guard || handshake >= 0)
            return "unmatched tile guard or interrupted handshake";
          guard.reset();
        } else if ((guard == 0 && t) || (guard == 2 && t + 1 != tiles) ||
                   (guard == 1 && t + 1 == tiles) || (guard == -1 && !t) ||
                   (guard == -2 && t < 2)) {
          continue;
        } else if (auto error = issue(i); !error.empty()) {
          return "independent tile " + std::to_string(t) + " issue " +
                 std::to_string(pc) + " (" + i.op + "): " + error;
        }
      }
      if (guard || handshake >= 0 || pair >= 0 || pendingStore >= 0 ||
          reloads || issued != (t + 1 == tiles ? mmas : bodyMMAs))
        return "incomplete independent tile or interrupted handshake";
      if (p.accHandoff && t + 1 < tiles)
        if (auto error = handoffEdge(); !error.empty())
          return error;
      if (t + 1 < tiles && !tile(t + 1).prefetched())
        return "missing next tile prefetch";
      if (t >= 2)
        if (auto error = tile(t - 2).finish(true); !error.empty())
          return error;
    }
    if (written != tiles - 1 || drained != tiles - 1)
      return "return before final DMA completion or event unbind";
    if (auto error = tile(tiles - 2).finish(true); !error.empty())
      return error;
    return tile(tiles - 1).finish(true);
  }
};
} // namespace

std::string buddy::bdl::verifyPlan(const BDLPlan &p) {
  if (std::string error = checkLayout(p); !error.empty())
    return error;
  if (!p.m || !p.n)
    return {};
  if (p.vectorAdd())
    return verifyPanelPipeline(p);
  if (p.independent())
    return IndependentVerifier(p).run();
  if (p.inter())
    return verifyWave(p);
  TileVerifier first(p);
  if (std::string error = first.run(); !error.empty())
    return error;
  // Prove the first and subsequent tiles of a stripe separately.
  // Only the resident operand carries state between them.
  if (p.resident && Layout(p).innerTiles() > 1)
    return TileVerifier(p, &first).run();
  return {};
}
