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
  if (p.deferDrain && (p.eventConsumer != "rvv" || l.panels() != 1))
    return "deferred drain requires single-panel RVV event consumption";
  if (p.inter() && (!p.m || !p.n || (p.m <= p.tm && p.n <= p.tn)))
    return "cross-tile pipeline requires multiple output tiles";
  if (!p.inter() || !p.k) {
    if (p.inputsFirst || p.retireAt != 1)
      return "cross-tile issue order requires an active first panel";
  } else if (p.retireAt < 1 ||
             p.retireAt > rows * cols * (p.tk / Target::mmaK)) {
    return "retire_at must refer to a first-panel MMA";
  }
  if (p.resident && (!p.m || !p.n || !p.k || l.panels() > p.depth))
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
  for (int64_t s = 0; s < l.outputSlots(); ++s)
    if (!allocate(l.c(s), l.cdBytes()) || !allocate(l.d(s), l.cdBytes()))
      return "SPM output allocation overlaps or crosses a bank";
  for (int64_t s = 0; s < l.inputSlots(); ++s)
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
  bool first;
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
      : p(p), l(p), rows(p.tm / Target::mmaM), cols(p.tn / Target::mmaN),
        steps(p.tk / Target::mmaK), first(!previous) {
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

  std::string dma(const Instruction &i, int64_t offset) {
    int64_t desc = i.desc;
    if (desc < 0 || desc > 3 || i.role.size() != 1 ||
        i.role[0] != "ABCD"[desc] || (i.op == "dma.store") != (desc == 3))
      return "DMA descriptor role or direction mismatch";
    if (i.id != (desc < 2 ? 0 : desc == 2 ? 1 : 3) || !events[i.id].bound)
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
      if (i.first && !first) {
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
          i.count - (i.first && !first) != e.arrivals)
        return "incorrect event arrival count or queue deadlock";
      if (i.id == 0) {
        int resident = p.residentRole() == 'A' ? 0 : 1;
        if (!busy[1 - resident] || busy[resident] != (!p.resident || first) ||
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
    if (!busy[2] || events[1].arrivals != 1)
      return false;
    if (!l.panels())
      return !events[0].bound;
    return nextPanel[0] == 1 && nextPanel[1] == 1 &&
           events[0].arrivals == (p.resident && !first ? 1u : 2u);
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
} // namespace

std::string buddy::bdl::verifyPlan(const BDLPlan &p) {
  if (std::string error = checkLayout(p); !error.empty())
    return error;
  if (!p.m || !p.n)
    return {};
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
