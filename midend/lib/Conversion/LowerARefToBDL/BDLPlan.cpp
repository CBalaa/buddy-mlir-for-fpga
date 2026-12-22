//===- BDLPlan.cpp - Allocate and schedule E6 tile programs ---------------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "BDL/BDLPlan.h"
#include "llvm/Support/JSON.h"

using namespace buddy::bdl;
namespace {
using Target = BDLTargetInfo;

enum Event { InputsReady, SeedReady, Drained, Written };
enum Descriptor { A, B, C, D };

struct Scheduler {
  BDLPlan &p;
  Layout l;
  int64_t rows, cols;

  bool earlyInput, lateWrite;

  Scheduler(BDLPlan &plan, WaitPlacement placement)
      : p(plan), l(plan), rows(p.tm / Target::mmaM), cols(p.tn / Target::mmaN),
        earlyInput(placement == WaitPlacement::EarlyInput ||
                   placement == WaitPlacement::Edges),
        lateWrite(placement == WaitPlacement::LateWrite ||
                  placement == WaitPlacement::Edges) {}

  Instruction &add(const char *name, int64_t id = 0) {
    Instruction &i = p.program.emplace_back();
    i.op = name;
    i.id = id;
    return i;
  }

  void wait(Event id, int64_t count = 1) {
    Instruction &w = add("event.wait", id);
    w.count = count;
    w.first = id == InputsReady && p.resident;
    add("event.clear", id);
    add("event.ack", id);
    add("event.unbind", id);
  }

  void drain() {
    add("event.bind", Drained);
    add("rvm.arrive", Drained);
    if (!p.deferDrain)
      wait(Drained);
  }

  void dma(Descriptor desc, Event event, int64_t addr, int64_t panel = 0) {
    Instruction &i = add(desc == D ? "dma.store" : "dma.load", event);
    i.desc = desc;
    i.role = "ABCD"[desc];
    i.addr = addr;
    i.panel = panel;
    i.first = p.resident && i.role[0] == p.residentRole();
  }

  void seed() {
    add("event.bind", SeedReady);
    dma(C, SeedReady, l.c());
  }

  void prefetch(int64_t panel, bool bind = true) {
    if (bind)
      add("event.bind", InputsReady);
    if (p.bFirst)
      dma(B, InputsReady, l.b(panel % p.depth), panel);
    dma(A, InputsReady, l.a(panel % p.depth), panel);
    if (!p.bFirst)
      dma(B, InputsReady, l.b(panel % p.depth), panel);
  }

  // Both groups are independent and keep their own descriptor and event
  // until acknowledged. Preserve the logical placement's preferred order.
  void startTile() {
    if (p.inputEvents == "merged") {
      add("event.bind", InputsReady);
      if (!p.inputsFirst)
        dma(C, InputsReady, l.c());
      prefetch(0, false);
      if (p.inputsFirst)
        dma(C, InputsReady, l.c());
      return;
    }
    if (!p.inputsFirst)
      seed();
    if (l.panels())
      prefetch(0);
    if (p.inputsFirst)
      seed();
  }

  void writeback() {
    if (p.relu) {
      Instruction &relu = add("rvv.relu");
      relu.addr = l.d();
      relu.count = p.tm * p.tn;
      add("rvv.fence");
    }
    add("event.bind", Written);
    dma(D, Written, l.d());
  }

  // A guard applies to the complete group of commands. Coordinates and
  // ping-pong addresses refer to the selected tile, including at a strip
  // boundary where the resident input must be refreshed.
  template <class Body> void tile(int64_t delta, Body body) {
    add("tile.begin").delta = delta;
    body();
    add("tile.end");
  }

  void memory(Descriptor role, int64_t reg, int64_t addr, int64_t stride) {
    Instruction &i = add(role == D ? "rvm.store" : "rvm.load");
    i.reg = reg;
    i.role = "ABCD"[role];
    i.addr = addr;
    i.stride = stride;
  }

  void accumulator(Descriptor role, int64_t r, int64_t c) {
    int64_t base = role == C ? l.c() : l.d();
    memory(role, Target::mRegs + r * cols + c,
           base + 4 * (r * Target::mmaM * p.tn + c * Target::mmaN), 4 * p.tn);
  }

  void accumulators(Descriptor role) {
    for (int64_t r = 0; r < rows; ++r)
      for (int64_t c = 0; c < cols; ++c)
        accumulator(role, r, c);
  }

  // At equal distances finish ownership handoffs before reusing either
  // the D descriptor or a two-stage input slot. The three-stage layout
  // permits t+1 to be prefetched before the acknowledgement for t-1.
  void issueTransfers(int64_t issued) {
    if (issued == p.writebackWaitAt)
      tile(-2, [&] { wait(Written); });
    if (issued == p.drainAt)
      tile(-1, [&] { wait(Drained); });
    if (issued == p.prefetchAt)
      tile(1, [&] { startTile(); });
    if (issued == p.writebackAt)
      tile(-1, [&] { writeback(); });
  }

  void compute(int64_t slot, bool retirePrevious = false) {
    int64_t steps = p.tk / Target::mmaK;
    int64_t issued = 0;
    auto group = [&](int64_t step) {
      return (step % p.groups) * (rows + cols);
    };
    auto load = [&](int64_t step) {
      for (int64_t r = 0; r < rows; ++r)
        memory(A, group(step) + r,
               l.a(slot) + r * Target::mmaM * p.tk + step * Target::mmaK, p.tk);
      for (int64_t c = 0; c < cols; ++c)
        memory(B, group(step) + rows + c,
               l.b(slot) + c * Target::mmaN * p.tk + step * Target::mmaK, p.tk);
    };
    if (p.groups == 2)
      load(0);
    for (int64_t s = 0; s < steps; ++s) {
      // When a second register group fits, issue its loads before the
      // current MMAs. No barrier is needed within the RVM scoreboard.
      if (p.groups == 1)
        load(s);
      else if (s + 1 < steps)
        load(s + 1);
      for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < cols; ++c) {
          Instruction &mma = add("rvm.mma");
          mma.reg = Target::mRegs + r * cols + c;
          mma.lhs = group(s) + r;
          mma.rhs = group(s) + rows + c;
          if (p.independent()) {
            issueTransfers(++issued);
            continue;
          }
          // The prior D has its own SPM slot. Confirm any outstanding
          // drain and start its epilogue while this tile uses the Acc file.
          // Only acknowledge the DMA after issuing the remaining MMAs.
          if (retirePrevious && ++issued == p.retireAt) {
            if (p.deferDrain) {
              // The current tile's independent loads and initial MMA(s)
              // can issue before the scalar observes the previous drain.
              // That drain protects both D(t-1) and the input slots that
              // the DMA for t+1 is about to reuse.
              tile(-1, [&] { wait(Drained); });
              tile(1, [&] { startTile(); });
            }
            tile(-1, [&] { writeback(); });
          }
        }
    }
    if (retirePrevious && !lateWrite)
      tile(-1, [&] { wait(Written); });
  }

  void step(int64_t panel, bool last, bool first = false) {
    if (!first || !earlyInput)
      wait(InputsReady, 2);
    bool intra = p.depth == 2 && p.pipeline != "inter";
    if (last && p.inter() && !p.deferDrain) {
      // Acknowledging the last input pair releases both descriptors.
      // The next tile's panel 0 occupies the other input slot, including
      // for an odd number of panels. Its completion is consumed next tile.
      tile(1, [&] { startTile(); });
    } else if (!last && intra) {
      prefetch(panel + 1);
    }
    compute(panel % p.depth, first);
    // In the opt-in merged schedule, the *next* panel's m.wfe and ordered
    // acknowledgement subsume this drain for the sole RVM reader.
    if (!last && p.mode != "merge-ab-drain")
      drain();
    if (!last && !intra)
      prefetch(panel + 1);
  }

  // For t>0 the preceding iteration left C(t), AB(t,0) in flight and
  // D(t-1) drained or awaiting its E2 acknowledgement on the loop backedge.
  // E0/E1/E2/E3 each have one use at a time and all waits stay contiguous.
  void crossTile() {
    const int64_t panels = l.panels();
    tile(0, [&] {
      add("rvm.config");
      startTile();
    });
    wait(SeedReady);
    // m.wfe drains prior RVM operations. Keep it ahead of the C loads
    // when the input transfers can finish alongside the seed DMA.
    if (earlyInput)
      wait(InputsReady, 2);
    if (!panels)
      tile(1, [&] { startTile(); });
    accumulators(C);
    if (panels) {
      // Peel panel 0 to finalize D(t-1) once. Repeat only interior
      // pairs so that the next tile's transfers occur exactly once too.
      step(0, panels == 1, true);
      if (panels >= 4) {
        add("repeat.begin").count = (panels - 2) / 2;
        step(1, false);
        step(2, false);
        add("repeat.end");
      }
      if (panels >= 3 && panels % 2)
        step(panels - 2, false);
      if (panels >= 2)
        step(panels - 1, true);
    } else {
      tile(-1, [&] {
        writeback();
        wait(Written);
      });
    }
    accumulators(D);
    // D(t-1) and D(t) occupy disjoint slots. Finish the previous DMA
    // handshake after issuing the current stores, before their E2 drain.
    if (lateWrite)
      tile(-1, [&] { wait(Written); });
    drain();
    tile(2, [&] {
      if (p.deferDrain)
        wait(Drained);
      writeback();
      wait(Written);
    });
  }

  // One K panel per tile. The input and output rings are independent.
  // D(t-1) uses the opposite accumulator group when stored in iteration t.
  void independentTiles() {
    tile(0, [&] {
      add("rvm.config");
      startTile();
    });
    bool split = p.inputEvents == "split";
    if (split)
      wait(SeedReady);
    else
      wait(InputsReady, 3);
    if (p.interleaveCD) {
      if (split)
        wait(InputsReady, 2);
      for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < cols; ++c) {
          tile(-1, [&] { accumulator(D, r, c); });
          accumulator(C, r, c);
        }
      tile(-1, [&] { drain(); });
    } else {
      accumulators(C);
      if (split)
        wait(InputsReady, 2);
    }
    compute(0);
    if (!p.interleaveCD) {
      accumulators(D);
      drain();
    }
    // There is no further iteration to consume either outstanding event.
    // Even a two-tile grid has a D(t-1) here, but no guard -2 ever ran.
    tile(2, [&] {
      wait(Written);
      if (p.interleaveCD) {
        accumulators(D);
        drain();
      }
      wait(Drained);
      writeback();
      wait(Written);
    });
  }

  void run() {
    p.program.clear();
    if (!p.m || !p.n)
      return;
    if (p.independent())
      return independentTiles();
    if (p.inter())
      return crossTile();
    add("rvm.config");
    seed();
    wait(SeedReady);
    accumulators(C);
    int64_t panels = l.panels();
    if (panels) {
      prefetch(0);
      // The steady state has a two-panel period for both depths. Keep
      // panel 0 resident in slot 0 on entry, and panel 2 there on exit.
      int64_t pairs = (panels - 1) / 2;
      if (pairs) {
        add("repeat.begin").count = pairs;
        step(0, false);
        step(1, false);
        add("repeat.end");
      }
      if (panels % 2 == 0)
        step(panels - 2, false);
      step(panels - 1, true);
    }
    accumulators(D);
    drain();
    writeback();
    wait(Written);
  }
};
} // namespace

std::string buddy::bdl::schedule(BDLPlan &plan, bool autoResident,
                                 WaitPlacement placement) {
  if (plan.eventConsumer != "rvm" && plan.eventConsumer != "rvv")
    return "unknown event consumer";
  if (!plan.pipeline.empty() && plan.pipeline != "serial" &&
      plan.pipeline != "intra" && !plan.inter())
    return "expected serial, intra, inter or both";
  if (plan.order != "nm" && plan.order != "mn")
    return "expected nm or mn tile order";
  if (plan.mode != "serial" && plan.mode != "double-buffer" &&
      plan.mode != "merge-ab-drain")
    return "expected serial, double-buffer or merge-ab-drain";
  if (plan.banks != "split" && plan.banks != "compact")
    return "expected banks=split or compact";
  if ((plan.groups != 1 && plan.groups != 2) ||
      (plan.depth != 1 && plan.depth != 2))
    return "depth and groups must each be 1 or 2";
  if (plan.mode == "serial" || plan.depth == 1 || plan.pipeline == "serial") {
    plan.mode = "serial";
    plan.depth = 1;
    if (!plan.pipeline.empty())
      plan.pipeline = "serial";
  }
  if (plan.tm <= 0 || plan.tn <= 0 || plan.tk <= 0)
    return "tile dimensions must be positive";

  // Restrict rows and columns to a power of two for naturally page-aligned
  // 16-row groups. A 256-byte row is the maximum for a 4 KiB translation.
  auto choose = [](int64_t request, int64_t min, int64_t max) {
    while (max > min && max > request)
      max /= 2;
    return max;
  };
  if (plan.independent()) {
    if (!plan.deferDrain || placement != WaitPlacement::Original ||
        !plan.inter() || plan.mode != "double-buffer" || plan.depth != 2)
      return "independent transfers require a deferred cross-tile "
             "double-buffer "
             "schedule with original wait placement";
    if (plan.tm != choose(plan.tm, Target::mmaM, 64) ||
        plan.tn != choose(plan.tn, Target::mmaN, 64) ||
        plan.tk !=
            choose(plan.tk, Target::mmaK, Target::pageSize / Target::mmaM))
      return "independent transfers require exact supported tile dimensions";
  }
  plan.tm = choose(plan.tm, Target::mmaM, 64);
  plan.tn = choose(plan.tn, Target::mmaN, 64);
  plan.tk = choose(plan.tk, Target::mmaK, Target::pageSize / Target::mmaM);

  const bool allowResident = plan.resident;
  const bool inputsFirst = plan.inputsFirst;
  const int64_t retireAt = plan.retireAt;
  std::string pipeline = plan.pipeline;
  auto requestedMode = plan.mode;
  auto requestedDepth = plan.depth;
  std::string error;
  for (;;) {
    // Retiling can turn a single output into a grid, so reconsider both
    // the outer pipeline and residency on every candidate.
    plan.pipeline = pipeline;
    if (plan.inter() &&
        (!plan.m || !plan.n || (plan.m <= plan.tm && plan.n <= plan.tn)))
      plan.pipeline = pipeline == "both" ? "intra" : "serial";
    plan.inputsFirst = plan.inter() && plan.k && inputsFirst;
    // Retiling can shrink the first panel. Acknowledge the old D before
    // the end of this panel even if its ideal placement was later.
    int64_t panelMMAs = (plan.tm / Target::mmaM) * (plan.tn / Target::mmaN) *
                        (plan.tk / Target::mmaK);
    plan.retireAt = plan.inter() && plan.k
                        ? std::clamp<int64_t>(retireAt, 1, panelMMAs)
                        : 1;
    plan.mode = plan.pipeline == "serial" ? "serial" : requestedMode;
    plan.depth = plan.pipeline == "serial" ? 1 : requestedDepth;
    // Register pressure and padding may force a smaller physical M tile.
    // Reevaluate the opportunity on each actual candidate.
    plan.resident = allowResident && plan.m && plan.n && plan.k &&
                    (!autoResident || Layout(plan).innerTiles() > 1) &&
                    Layout(plan).panels() <= plan.depth;
    if (plan.eventConsumer == "rvv" &&
        (!plan.inter() || plan.mode != "double-buffer" || plan.relu))
      return "RVV event consumer requires cross-tile double-buffer without "
             "ReLU";
    if (plan.deferDrain &&
        (plan.eventConsumer != "rvv" || Layout(plan).panels() != 1))
      return "deferred drain requires single-panel RVV event consumption";
    if (placement != WaitPlacement::Original &&
        (!plan.inter() || Layout(plan).panels() != 1))
      return "wait placement requires a single-panel cross-tile pipeline";
    Scheduler(plan, placement).run();
    error = verifyPlan(plan);
    if (error.empty() || plan.independent())
      return error;
    // Reduce live M groups, then reduce pressure on the Acc file by
    // retiling, then try a single-slot serial schedule.
    if (plan.groups > 1) {
      plan.groups = 1;
    } else if (plan.tm > Target::mmaM || plan.tn > Target::mmaN) {
      if (plan.tm >= plan.tn)
        plan.tm /= 2;
      else
        plan.tn /= 2;
    } else if (plan.tk > Target::mmaK) {
      plan.tk /= 2;
    } else if (plan.inter()) {
      pipeline = pipeline == "both" ? "intra" : "serial";
    } else if (plan.depth > 1) {
      requestedMode = "serial";
      requestedDepth = 1;
      if (!pipeline.empty())
        pipeline = "serial";
    } else {
      return error;
    }
  }
}

void buddy::bdl::printPlan(const BDLPlan &p, llvm::raw_ostream &os) {
  using namespace llvm;
  Layout l(p);
  json::Array program;
  int64_t m = divideCeil(p.m, p.tm), n = divideCeil(p.n, p.tn);
  int64_t tiles = m * n;
  // Half-open ranges in the serialized issue list, including the repeat
  // markers. Short reductions have a prologue followed by a straight tail.
  int64_t end = p.program.size(), steady = end, tail = end, repetitions = 0;
  int64_t mma = 0, sync = 0, bytes = 0, factor = 1;
  int64_t active = tiles, first = l.outerTiles();
  for (auto [pc, i] : llvm::enumerate(p.program)) {
    json::Object fields{
        {"op", i.op},       {"id", i.id},     {"count", i.count},
        {"desc", i.desc},   {"addr", i.addr}, {"reg", i.reg},
        {"lhs", i.lhs},     {"rhs", i.rhs},   {"stride", i.stride},
        {"panel", i.panel}, {"role", i.role}, {"first", i.first}};
    if (i.op == "tile.begin")
      fields["delta"] = i.delta;
    program.emplace_back(std::move(fields));
    if (i.op == "tile.begin") {
      // A first-only resident transfer occurs at each strip boundary
      // contained in the selected range of *target* tile ordinals.
      const bool here = i.delta == 0 || i.delta == 2;
      active = here ? 1 : tiles - (i.delta == -2 ? 2 : 1);
      const int64_t lo = i.delta == 1 ? 1 : i.delta == 2 ? tiles - 1 : 0;
      first = divideCeil(lo + active, l.innerTiles()) -
              divideCeil(lo, l.innerTiles());
    } else if (i.op == "tile.end") {
      active = tiles;
      first = l.outerTiles();
    } else if (i.op == "repeat.begin") {
      steady = pc;
      repetitions = factor = i.count;
    } else if (i.op == "repeat.end") {
      tail = pc + 1;
      factor = 1;
    } else if (steady == end &&
               ((i.op == "event.wait" && i.id == InputsReady) ||
                i.op == "rvm.store")) {
      steady = tail = pc;
    }
    if (i.op == "rvm.mma")
      mma += factor * active;
    if (i.op == "event.wait" || i.op == "rvv.fence")
      sync += factor * active;
    if (i.op == "dma.load" || i.op == "dma.store") {
      int64_t size = i.desc == A   ? l.aBytes()
                     : i.desc == B ? l.bBytes()
                                   : l.cdBytes();
      bytes += factor * size * (i.first ? first : active);
    }
  }
  json::Object phases{{"prologue", json::Array{0, steady}},
                      {"steady", json::Array{steady, tail}},
                      {"repetitions", repetitions},
                      {"epilogue", json::Array{tail, end}}};
  int64_t slots = l.inputSlots();
  int64_t spm = tiles ? (l.cSlots() + l.outputSlots()) * l.cdBytes() +
                            slots * (l.aBytes() + l.bBytes())
                      : 0;
  json::Array buffers;
  auto allocation = [&](StringRef name, int64_t slot, int64_t addr,
                        int64_t size) {
    buffers.emplace_back(
        json::Object{{"role", name},
                     {"slot", slot},
                     {"addr", addr},
                     {"bytes", size},
                     {"bank", (addr - Target::engineBase) / Target::bankSize}});
  };
  if (tiles) {
    for (int64_t s = 0; s < l.cSlots(); ++s)
      allocation("C", s, l.c(s), l.cdBytes());
    for (int64_t s = 0; s < slots; ++s) {
      allocation("A", s, l.a(s), l.aBytes());
      allocation("B", s, l.b(s), l.bBytes());
    }
    for (int64_t s = 0; s < l.outputSlots(); ++s)
      allocation("D", s, l.d(s), l.cdBytes());
  }
  int64_t rows = p.tm / Target::mmaM, cols = p.tn / Target::mmaN;
  int64_t groups = std::min(p.groups, p.tk / Target::mmaK);
  json::Object resources{
      {"spm", std::move(buffers)},
      {"m_registers", tiles && slots ? (rows + cols) * groups : 0},
      {"acc_registers", tiles ? rows * cols * p.accGroups : 0},
      {"m_tiles", m},
      {"n_tiles", n},
      {"packed_bytes", l.packedBytes()},
      {"k_panels", l.panels()}};
  int64_t conflicts = 0;
  if (tiles && p.banks == "compact" && slots == 2) {
    if (p.pipeline != "inter")
      conflicts += (l.panels() - 1) * tiles;
    if (p.inter())
      conflicts += tiles - 1;
  }
  json::Object stats{{"dma_bytes", bytes},
                     {"mma", mma},
                     {"sync", sync},
                     {"spm_bytes", spm},
                     {"bank_conflict_pairs", conflicts}};
  json::Object target{{"default_base", Target::defaultBase},
                      {"engine_base", Target::engineBase},
                      {"bank_bytes", Target::bankSize},
                      {"page_bytes", Target::pageSize},
                      {"workspace_bytes", Target::workspaceBytes},
                      {"num_banks", Target::numBanks},
                      {"events", Target::events},
                      {"wait_slots", Target::waitSlots},
                      {"mma_m", Target::mmaM},
                      {"mma_n", Target::mmaN},
                      {"mma_k", Target::mmaK},
                      {"m_registers", Target::mRegs},
                      {"acc_registers", Target::accRegs}};
  json::Object result{{"m", p.m},
                      {"n", p.n},
                      {"k", p.k},
                      {"tm", p.tm},
                      {"tn", p.tn},
                      {"tk", p.tk},
                      {"depth", p.depth},
                      {"groups", p.groups},
                      {"nk", p.nk},
                      {"init", p.init},
                      {"inplace", p.inplace},
                      {"relu", p.relu},
                      {"resident", p.resident},
                      {"mode", p.mode},
                      {"banks", p.banks},
                      {"program", std::move(program)},
                      {"phases", std::move(phases)},
                      {"resources", std::move(resources)},
                      {"target", std::move(target)},
                      {"stats", std::move(stats)}};
  if (!p.pipeline.empty()) {
    result["pipeline"] = p.pipeline;
    result["order"] = p.order;
    result["b_first"] = p.bFirst;
    result["inputs_first"] = p.inputsFirst;
    result["retire_at"] = p.retireAt;
    if (p.independent()) {
      result["drain_at"] = p.drainAt;
      result["prefetch_at"] = p.prefetchAt;
      result["writeback_at"] = p.writebackAt;
      result["writeback_wait_at"] = p.writebackWaitAt;
      result["input_stages"] = p.inputStages;
      result["acc_groups"] = p.accGroups;
      result["interleave_cd"] = p.interleaveCD;
      result["input_events"] = p.inputEvents;
    }
    if (p.eventConsumer != "rvm")
      result["event_consumer"] = p.eventConsumer;
    if (p.deferDrain)
      result["defer_drain"] = true;
  }
  os << json::Value(std::move(result)) << '\n';
}
