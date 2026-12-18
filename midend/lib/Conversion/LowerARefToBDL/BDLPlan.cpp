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

  explicit Scheduler(BDLPlan &plan)
      : p(plan), l(plan), rows(p.tm / Target::mmaM), cols(p.tn / Target::mmaN) {
  }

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
    wait(Drained);
  }

  void dma(Descriptor desc, Event event, int64_t addr, int64_t panel = 0) {
    Instruction &i = add(desc == D ? "dma.store" : "dma.load", event);
    i.desc = desc;
    i.role = "ABCD"[desc];
    i.addr = addr;
    i.panel = panel;
    i.first = desc == B && p.resident;
  }

  void prefetch(int64_t panel) {
    add("event.bind", InputsReady);
    dma(A, InputsReady, l.a(panel % p.depth), panel);
    dma(B, InputsReady, l.b(panel % p.depth), panel);
  }

  void memory(Descriptor role, int64_t reg, int64_t addr, int64_t stride) {
    Instruction &i = add(role == D ? "rvm.store" : "rvm.load");
    i.reg = reg;
    i.role = "ABCD"[role];
    i.addr = addr;
    i.stride = stride;
  }

  void accumulators(Descriptor role) {
    int64_t base = role == C ? l.c() : l.d();
    for (int64_t r = 0; r < rows; ++r)
      for (int64_t c = 0; c < cols; ++c)
        memory(role, Target::mRegs + r * cols + c,
               base + 4 * (r * Target::mmaM * p.tn + c * Target::mmaN),
               4 * p.tn);
  }

  void compute(int64_t slot) {
    int64_t steps = p.tk / Target::mmaK;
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
        }
    }
  }

  void step(int64_t panel, bool last) {
    wait(InputsReady, 2);
    if (!last && p.depth == 2)
      prefetch(panel + 1);
    compute(panel % p.depth);
    // In the opt-in merged schedule, the *next* panel's m.wfe and ordered
    // acknowledgement subsume this drain for the sole RVM reader.
    if (!last && p.mode != "merge-ab-drain")
      drain();
    if (!last && p.depth == 1)
      prefetch(panel + 1);
  }

  void run() {
    p.program.clear();
    if (!p.m || !p.n)
      return;
    add("rvm.config");
    add("event.bind", SeedReady);
    dma(C, SeedReady, l.c());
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
    if (p.relu) {
      Instruction &relu = add("rvv.relu");
      relu.addr = l.d();
      relu.count = p.tm * p.tn;
      add("rvv.fence");
    }
    add("event.bind", Written);
    dma(D, Written, l.d());
    wait(Written);
  }
};
} // namespace

std::string buddy::bdl::schedule(BDLPlan &plan, bool autoResident) {
  if (plan.mode != "serial" && plan.mode != "double-buffer" &&
      plan.mode != "merge-ab-drain")
    return "expected serial, double-buffer or merge-ab-drain";
  if (plan.banks != "split" && plan.banks != "compact")
    return "expected banks=split or compact";
  if ((plan.groups != 1 && plan.groups != 2) ||
      (plan.depth != 1 && plan.depth != 2))
    return "depth and groups must each be 1 or 2";
  if (plan.mode == "serial" || plan.depth == 1) {
    plan.mode = "serial";
    plan.depth = 1;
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
  plan.tm = choose(plan.tm, Target::mmaM, 64);
  plan.tn = choose(plan.tn, Target::mmaN, 64);
  plan.tk = choose(plan.tk, Target::mmaK, Target::pageSize / Target::mmaM);

  bool allowResident = plan.resident;
  std::string error;
  for (;;) {
    // Register pressure and padding may force a smaller physical M tile.
    // Reevaluate the opportunity on each actual candidate.
    plan.resident = allowResident && plan.m && plan.n && plan.k &&
                    (!autoResident || plan.m > plan.tm) &&
                    Layout(plan).panels() <= plan.depth;
    Scheduler(plan).run();
    error = verifyPlan(plan);
    if (error.empty())
      return {};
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
    } else if (plan.depth > 1) {
      plan.mode = "serial";
      plan.depth = 1;
    } else {
      return error;
    }
  }
}

void buddy::bdl::printPlan(const BDLPlan &p, llvm::raw_ostream &os) {
  using namespace llvm;
  Layout l(p);
  json::Array program;
  // Half-open ranges in the serialized issue list, including the repeat
  // markers. Short reductions have a prologue followed by a straight tail.
  int64_t end = p.program.size(), steady = end, tail = end, repetitions = 0;
  int64_t mma = 0, sync = 0, bytes = 0, residentBytes = 0, factor = 1;
  for (auto [pc, i] : llvm::enumerate(p.program)) {
    program.emplace_back(json::Object{{"op", i.op},
                                      {"id", i.id},
                                      {"count", i.count},
                                      {"desc", i.desc},
                                      {"addr", i.addr},
                                      {"reg", i.reg},
                                      {"lhs", i.lhs},
                                      {"rhs", i.rhs},
                                      {"stride", i.stride},
                                      {"panel", i.panel},
                                      {"role", i.role},
                                      {"first", i.first}});
    if (i.op == "repeat.begin") {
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
      mma += factor;
    if (i.op == "event.wait" || i.op == "rvv.fence")
      sync += factor;
    if (i.op == "dma.load" || i.op == "dma.store") {
      int64_t size = i.desc == A   ? l.aBytes()
                     : i.desc == B ? l.bBytes()
                                   : l.cdBytes();
      (i.first ? residentBytes : bytes) += factor * size;
    }
  }
  json::Object phases{{"prologue", json::Array{0, steady}},
                      {"steady", json::Array{steady, tail}},
                      {"repetitions", repetitions},
                      {"epilogue", json::Array{tail, end}}};
  int64_t m = divideCeil(p.m, p.tm), n = divideCeil(p.n, p.tn);
  int64_t tiles = m * n, slots = std::min(p.depth, l.panels());
  int64_t spm = tiles ? 2 * l.cdBytes() + slots * (l.aBytes() + l.bBytes()) : 0;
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
    allocation("C", 0, l.c(), l.cdBytes());
    for (int64_t s = 0; s < slots; ++s) {
      allocation("A", s, l.a(s), l.aBytes());
      allocation("B", s, l.b(s), l.bBytes());
    }
    allocation("D", 0, l.d(), l.cdBytes());
  }
  int64_t rows = p.tm / Target::mmaM, cols = p.tn / Target::mmaN;
  int64_t groups = std::min(p.groups, p.tk / Target::mmaK);
  json::Object resources{
      {"spm", std::move(buffers)},
      {"m_registers", tiles && slots ? (rows + cols) * groups : 0},
      {"acc_registers", tiles ? rows * cols : 0},
      {"m_tiles", m},
      {"n_tiles", n},
      {"packed_bytes", l.packedBytes()},
      {"k_panels", l.panels()}};
  json::Object stats{{"dma_bytes", bytes * tiles + residentBytes * n},
                     {"mma", mma * tiles},
                     {"sync", sync * tiles},
                     {"spm_bytes", spm},
                     {"bank_conflict_pairs", p.banks == "compact" && slots == 2
                                                 ? (l.panels() - 1) * tiles
                                                 : 0}};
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
  os << json::Value(std::move(result)) << '\n';
}
