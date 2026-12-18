//===- BDLVerify.cpp - Verify BDL resource and completion proofs ----------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "BDL/BDLPlan.h"
#include "llvm/ADT/StringRef.h"
#include <array>

using namespace buddy::bdl;
using llvm::StringRef;

namespace {
using Target = BDLTargetInfo;

// Keep the interpreter independent of the scheduler. Validate addresses
// against the packed tensor ABI, then reconstruct the effects of each issue.
std::string checkLayout(const BDLPlan &p) {
  if (p.m < 0 || p.n < 0 || p.k < 0)
    return "negative GEMM extent";
  if (!p.init && p.inplace)
    return "in-place C update requires a C input";
  if (p.mode != "serial" && p.mode != "double-buffer" &&
      p.mode != "merge-ab-drain")
    return "unknown synchronization mode";
  if (p.depth != (p.mode == "serial" ? 1 : 2))
    return "buffer depth incompatible with synchronization mode";
  if (p.banks != "split" && p.banks != "compact")
    return "unknown SPM bank policy";
  if (p.groups != 1 && p.groups != 2)
    return "expected one or two M register groups";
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

  Layout l(p);
  if (p.resident && (!p.m || !p.n || !p.k || l.panels() > p.depth))
    return "resident B generations exceed input slots";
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
  if (!allocate(l.c(), l.cdBytes()) || !allocate(l.d(), l.cdBytes()))
    return "SPM output allocation overlaps or crosses a bank";
  for (int64_t s = 0; s < std::min(p.depth, l.panels()); ++s)
    if (!allocate(l.a(s), l.aBytes()) || !allocate(l.b(s), l.bBytes()))
      return "SPM input allocation overlaps or crosses a bank";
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
  const int64_t rows, cols, steps;
  const bool first;
  std::array<Slot, 2> input[2];
  int64_t nextPanel[2] = {};
  Operand m[Target::mRegs];
  Accumulator acc[Target::accRegs];
  Event events[4];
  bool busy[4] = {};
  bool seedReady = false, outputReady = false, written = false;
  bool vectorBusy = false, activated = false;
  int64_t stored = 0;
  // The single RVM0 consumer port must be clear and acknowledged by E6
  // before it can be rebound. No other issues can split this handshake.
  StringRef required;
  int64_t port = -1;

  TileVerifier(const BDLPlan &p, const TileVerifier *previous = nullptr)
      : p(p), l(p), rows(p.tm / Target::mmaM), cols(p.tn / Target::mmaN),
        steps(p.tk / Target::mmaK), first(!previous) {
    if (previous) {
      input[1] = previous->input[1];
      for (Slot &b : input[1])
        b.loaded = 0;
    }
  }

  uint64_t loadMask(int64_t role) const {
    return (1ULL << (steps * (role == 0 ? rows : cols))) - 1;
  }

  std::string dma(const Instruction &i, int64_t offset) {
    int64_t desc = i.desc;
    if (desc < 0 || desc > 3 || i.role.size() != 1 ||
        i.role[0] != "ABCD"[desc] || (i.op == "dma.store") != (desc == 3))
      return "DMA descriptor role or direction mismatch";
    if (i.id != (desc < 2 ? 0 : desc == 2 ? 1 : 3) || !events[i.id].bound)
      return "DMA must produce its single bound event";
    if (busy[desc])
      return "DMA descriptor reused while in flight";
    if (i.first != (desc == 1 && p.resident))
      return "conditional DMA requires resident B";
    if (desc < 2) {
      if (i.panel < 0 || i.panel >= l.panels() ||
          i.panel + offset >= l.panels())
        return "DMA input panel outside packed DDR";
      int64_t panel = i.panel + offset;
      if (panel != nextPanel[desc]++)
        return "DMA skips or repeats a logical panel";
      int64_t s = panel % p.depth;
      if (i.addr != (desc ? l.b(s) : l.a(s)))
        return "DMA address outside assigned SPM slot";
      Slot &slot = input[desc][s];
      if (i.first && !first) {
        if (slot.version != panel || slot.pending || slot.borrowed)
          return "resident B unavailable for next tile";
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
    } else if (id == 1) {
      busy[2] = false;
      seedReady = true;
    } else if (id == 2) {
      outputReady = stored == rows * cols;
    } else {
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
      required = "event.wait";
      port = i.id;
    } else if (i.op == "event.wait") {
      // Producers are issued before their only waiter. DMA never waits on
      // the RVM, so backpressure cannot create a wait cycle at any positive
      // queue capacity. A future arrival cannot unblock a stalled E6.
      if (i.first != (i.id == 0 && p.resident) || i.count <= 0 || !e.arrivals ||
          i.count - (i.first && !first) != e.arrivals)
        return "incorrect event arrival count or queue deadlock";
      if (i.id == 0 && (!busy[0] || busy[1] != (!p.resident || first) ||
                        nextPanel[0] != nextPanel[1]))
        return "incomplete A/B event";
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
      if (offset / p.tk % Target::mmaM ||
          i.reg !=
              (step % p.groups) * (rows + cols) + (role ? rows : 0) + index)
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

  // State invariant at a steady-state backedge. The next even panel is
  // in flight in slot 0. In a two-slot plan the preceding odd panel may
  // still have outstanding RVM reads, discharged by the next merged wait.
  // No other work or register readers carry over to the following pair.
  bool atBackedge(int64_t panel) const {
    if (!seedReady || stored || vectorBusy || activated || port != -1 ||
        !events[0].bound || events[0].arrivals != 2 || !busy[0] || !busy[1] ||
        busy[2] || busy[3] || events[1].bound || events[2].bound ||
        events[3].bound)
      return false;
    for (int64_t role = 0; role < 2; ++role) {
      const auto &[even, odd] = input[role];
      if (even.version != panel || !even.pending || even.loaded ||
          even.borrowed)
        return false;
      if (p.depth == 2 && (odd.version != panel - 1 || odd.pending ||
                           odd.loaded != loadMask(role) ||
                           odd.borrowed != (p.mode == "merge-ab-drain")))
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

  std::string run() {
    if (p.program.empty() || p.program[0].op != "rvm.config")
      return "expected initial RVM configuration";
    size_t loop = 0;
    int64_t iteration = 0;
    bool ended = false;
    for (size_t pc = 1; pc < p.program.size(); ++pc) {
      const Instruction &i = p.program[pc];
      if (i.op == "repeat.begin") {
        if (loop || ended || !required.empty() || i.count < 1 ||
            i.count != (l.panels() - 1) / 2)
          return "invalid steady-state loop extent or nesting";
        if (nextPanel[0] != 1 || nextPanel[1] != 1)
          return "steady state requires the first panel on entry";
        loop = pc;
        continue;
      }
      if (i.op == "repeat.end") {
        if (!loop || !required.empty())
          return "unmatched steady-state loop end";
        // An iteration advances two panels. The slot for the next pair is
        // the same one as on entry, but holds a new generation.
        if (nextPanel[0] != 2 * iteration + 3 || nextPanel[1] != nextPanel[0])
          return "steady state failed to advance by two panels";
        ++iteration;
        int64_t count = p.program[loop].count;
        if (!atBackedge(2 * iteration))
          return "steady-state backedge has outstanding work or incomplete "
                 "panel";
        if (iteration == 2 && count > iteration) {
          // The first pair establishes the invariant. The second proves
          // the inductive step, including reuse of both slots. Remaining
          // iterations differ only by an even panel offset: DMA indices
          // advance by two, K steps by 2*steps, all guards stay constant
          // (resident B is impossible with three or more panels). The loop
          // extent guarantees the final prefetch is still inside DDR.
          for (int64_t role = 0; role < 2; ++role) {
            nextPanel[role] = 2 * count + 1;
            for (int64_t s = 0; s < p.depth; ++s)
              input[role][s].version = 2 * count - s;
          }
          for (int64_t r = 0; r < rows * cols; ++r)
            acc[r].next = 2 * count * steps;
          iteration = count;
        }
        if (iteration < count) {
          pc = loop;
        } else {
          ended = true;
          loop = 0;
          iteration = 0;
        }
        continue;
      }
      if (std::string error = issue(i, 2 * iteration); !error.empty())
        return "issue " + std::to_string(pc) + " (" + i.op + "): " + error;
    }
    if (loop)
      return "missing steady-state loop end";
    if (!written || !required.empty() || vectorBusy)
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
} // namespace

std::string buddy::bdl::verifyPlan(const BDLPlan &p) {
  if (std::string error = checkLayout(p); !error.empty())
    return error;
  if (!p.m || !p.n)
    return {};
  TileVerifier first(p);
  if (std::string error = first.run(); !error.empty())
    return error;
  // N is the outer loop. Only resident B carries state between M tiles.
  // Prove the first and subsequent M-tile cases separately.
  if (p.resident && p.m > p.tm)
    return TileVerifier(p, &first).run();
  return {};
}
