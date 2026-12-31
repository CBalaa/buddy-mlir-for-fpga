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
  MatrixSchedule matrix;

  bool earlyInput, lateWrite;

  Scheduler(BDLPlan &plan, WaitPlacement placement)
      : p(plan), l(plan), rows(p.tm / Target::mmaM), cols(p.tn / Target::mmaN),
        matrix(matrixSchedule(plan)),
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

  void dma(Descriptor desc, int64_t event, int64_t addr, int64_t panel = 0) {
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
    if (role == D && matrix == MatrixSchedule::ColumnPairs) {
      // Drain the Acc file in last-producer order.
      for (int64_t c = 0; c < cols; ++c)
        for (int64_t r = 0; r < rows; ++r)
          accumulator(role, r, c);
      return;
    }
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

  int64_t operandReg(Descriptor role, int64_t index, int64_t step) const {
    int64_t group = step % p.groups;
    if (role == A && matrix == MatrixSchedule::ColumnPairs)
      group = step % 2;
    if (role == A && matrix == MatrixSchedule::Handoff)
      group = deferredKSteps(p) == 2 ? (step + 1) % 2 : step == 0;
    return group * (rows + cols) + (role == A ? 0 : rows) + index;
  }

  void loadOperand(Descriptor role, int64_t index, int64_t step,
                   int64_t slot = 0) {
    int64_t base = role == A ? l.a(slot) : l.b(slot);
    int64_t width = role == A ? Target::mmaM : Target::mmaN;
    memory(role, operandReg(role, index, step),
           base + index * width * p.tk + step * Target::mmaK, p.tk);
  }

  void multiply(int64_t r, int64_t c, int64_t step = 0) {
    Instruction &mma = add("rvm.mma");
    mma.reg = Target::mRegs + r * cols + c;
    mma.lhs = operandReg(A, r, step);
    mma.rhs = operandReg(B, c, step);
  }

  // The last K slice stays live in M registers on the backedge. A store
  // consumes exactly one old Acc before we can seed it for the current tile.
  // The initial tile skips all old operations, including the old E2 arrival.
  void handoff() {
    for (int64_t r = 0; r < rows; ++r)
      for (int64_t c = 0; c < cols; ++c) {
        tile(-1, [&] {
          multiply(r, c, p.tk / Target::mmaK - 1);
          accumulator(D, r, c);
        });
        if (r * cols + c < p.accHandoff)
          accumulator(C, r, c);
      }
  }

  // Use the two spare A registers for the next tile's first K step.
  // Consume B by column, then reload it only after both old readers.
  // Store both rows of a column in last-producer order. Every seeded Acc
  // has already been released by its own store.
  template <class Load> void columnHandoff(Load operand) {
    int64_t stored = 0;
    auto store = [&] {
      accumulator(D, stored % rows, stored / rows);
      ++stored;
    };
    const int64_t last = p.tk / Target::mmaK - 1;
    for (int64_t c = 0; c < cols; c += 2) {
      int64_t row = c / 2;
      tile(-1, [&] {
        for (int64_t r = 0; r < rows; ++r)
          multiply(r, c, last);
        if (row)
          store();
      });
      operand(A, row, 0);
      // Let the next column's upper MMA cover the previous B read.
      tile(-1, [&] {
        multiply(0, c + 1, last);
        store();
        if (row)
          store();
      });
      if (row)
        accumulator(C, 0, row);
      operand(B, c, 0);
      tile(-1, [&] {
        multiply(1, c + 1, last);
        store();
      });
      if (!row)
        accumulator(C, 0, row);
      else
        multiply(0, row - 1);
      operand(B, c + 1, 0);
    }
    // A store is already in flight for every leading seed. Start the
    // remaining prefix MMA before the final old store and E2 arrival.
    tile(-1, store);
    // The next unseeded upper Acc was stored one column earlier. Queue
    // its C load behind the independent B loads, before the last old store.
    accumulator(C, 0, p.accHandoff);
    multiply(0, p.accHandoff - 1);
    tile(-1, store);
  }

  // The leading B payload is inherited within a stripe. Pair the first
  // new column's readers and seed its second row as soon as the old store
  // has released that Acc. This fills otherwise idle input-load slots.
  template <class Load> void retainedColumnHandoff(Load operand) {
    int64_t stored = 0;
    auto store = [&] {
      accumulator(D, stored % rows, stored / rows);
      ++stored;
    };
    const int64_t last = p.tk / Target::mmaK - 1;
    for (int64_t c = 0; c < cols; c += 2) {
      int64_t row = c / 2;
      tile(-1, [&] {
        for (int64_t r = 0; r < rows; ++r)
          multiply(r, c, last);
        if (row)
          store();
      });
      operand(A, row, 0);
      if (row)
        accumulator(C, 1, row - 1);
      tile(-1, [&] {
        multiply(0, c + 1, last);
        store();
        if (row)
          store();
      });
      if (row)
        accumulator(C, 0, row);
      operand(B, c, 0);
      tile(-1, [&] {
        multiply(1, c + 1, last);
        store();
      });
      if (!row) {
        accumulator(C, 0, 0);
      } else {
        // Both readers consume the retained B before its next K load.
        for (int64_t r = 0; r < rows; ++r)
          multiply(r, row - 1);
        operand(B, row - 1, 1);
      }
      operand(B, c + 1, 0);
    }
    tile(-1, store);
    accumulator(C, 1, p.accHandoff - 1);
    tile(-1, store);
  }

  // Keep both final K steps available while the earlier columns release
  // their Acc values. One later column supplies independent old work
  // between an Acc store and its next C seed.
  template <class Load> int64_t twoStepHandoff(Load operand) {
    const int64_t steps = p.tk / Target::mmaK;
    const int64_t pen = steps - 2, last = steps - 1;
    auto column = [&](int64_t c, int64_t step) {
      for (int64_t r = 0; r < rows; ++r)
        multiply(r, c, step);
    };
    tile(-1, [&] {
      column(0, pen);
      operand(B, 0, last);
    });
    for (int64_t c = 0; c < cols; ++c) {
      if (c + 1 < cols)
        tile(-1, [&] { column(c + 1, pen); });
      // For an even K-step count, K0 reuses the penultimate A group.
      // All of that group's readers have issued at this point.
      if (!(steps & 1) && c + 2 == cols)
        for (int64_t r = 0; r < rows; ++r)
          operand(A, r, 0);
      tile(-1, [&] {
        column(c, last);
        // Its penultimate readers have already issued. Keep this urgent
        // old operand ahead of the stores and the following tile's loads.
        if (c + 1 < cols)
          operand(B, c + 1, last);
        for (int64_t r = 0; r < rows; ++r)
          accumulator(D, r, c);
      });
      operand(B, c, 0);
      if (c)
        for (int64_t r = 0; r < rows; ++r)
          accumulator(C, r, c - 1);
    }
    // With an odd step count, K0 shares the final A group. Wait until
    // every old final reader has issued before submitting its replacement.
    if (steps & 1)
      for (int64_t r = 0; r < rows; ++r)
        operand(A, r, 0);
    tile(-1, [&] { drain(); });
    accumulator(C, 0, cols - 1);
    int64_t issued = 0;
    for (int64_t c = 0; c < cols; ++c)
      for (int64_t r = 0; r < rows; ++r) {
        multiply(r, c);
        issueTransfers(++issued);
        // Finish the last seed before its first user, while the earlier
        // columns already have initialized Acc values to compute with.
        if (!c && !r)
          for (int64_t next = 1; next < rows; ++next)
            accumulator(C, next, cols - 1);
        if (c + 1 == cols)
          operand(A, r, 1);
        if (r + 1 == rows)
          operand(B, c, 1);
      }
    return issued;
  }

  // Each column's last readers release both of its Acc values. Queue
  // their stores while the independent columns finish their final MMAs.
  void oneStepColumnTail() {
    const int64_t last = p.tk / Target::mmaK - 1;
    for (int64_t c = 0; c < cols; ++c) {
      for (int64_t r = 0; r < rows; ++r)
        multiply(r, c, last);
      for (int64_t r = 0; r < rows; ++r)
        accumulator(D, r, c);
    }
  }

  // The final tile consumes the same two-step backedge state without
  // creating a successor generation in either register file.
  void twoStepTail() {
    const int64_t pen = p.tk / Target::mmaK - 2, last = pen + 1;
    for (int64_t r = 0; r < rows; ++r)
      multiply(r, 0, pen);
    for (int64_t c = 0; c < cols; ++c) {
      loadOperand(B, c, last);
      if (c + 1 < cols)
        for (int64_t r = 0; r < rows; ++r)
          multiply(r, c + 1, pen);
      for (int64_t r = 0; r < rows; ++r)
        multiply(r, c, last);
      for (int64_t r = 0; r < rows; ++r)
        accumulator(D, r, c);
    }
  }

  bool earlyInputDrain = false;

  void compute(int64_t slot, bool retirePrevious = false,
               bool releaseInputs = false) {
    int64_t steps = p.tk / Target::mmaK;
    int64_t issued = 0;
    auto operand = [&](Descriptor role, int64_t index, int64_t step) {
      loadOperand(role, index, step, slot);
      // Keep the first B slice in its physical register between M blocks.
      // The logical request remains present for the inheritance proof and
      // emits a real load only at the beginning of an N stripe.
      p.program.back().first = p.retainB && role == B && step == 0;
    };
    auto load = [&](int64_t step) {
      for (int64_t r = 0; r < rows; ++r)
        operand(A, r, step);
      for (int64_t c = 0; c < cols; ++c)
        operand(B, c, step);
      // The conventional verifier requires an indivisible E2 handshake.
      // Only a non-final panel can release its input slot here. The
      // final E2 also protects D stores, so it stays after those stores.
      if (releaseInputs && step + 1 == steps)
        drain();
    };
    auto finishHandoff = [&] {
      tile(-1, [&] { drain(); });
      if (matrix == MatrixSchedule::Handoff && p.retainB &&
          deferredKSteps(p) == 1) {
        // The leading columns already have both C rows. Finish each
        // row's remaining seeds in its first-reader order, so its final
        // K0 reader can release A for the next K step sooner.
        for (int64_t r = 0; r < rows; ++r)
          for (int64_t c = p.accHandoff; c < cols; ++c)
            accumulator(C, r, c);
      } else if (matrix == MatrixSchedule::Handoff) {
        // A lower-row seed has had more independent work since its store
        // than the final upper-row seed. Keep that ready load first.
        accumulator(C, 1, 0);
        for (int64_t n = issued + 1; n < rows * cols; ++n)
          if (n != cols)
            accumulator(C, n / cols, n % cols);
      } else {
        for (int64_t n = issued; n < rows * cols; ++n)
          accumulator(C, n / cols, n % cols);
      }
    };
    bool byColumn = matrix == MatrixSchedule::ColumnPairs;
    bool twoStep = deferredKSteps(p) == 2;
    if (twoStep)
      issued = twoStepHandoff(operand);
    else if (matrix == MatrixSchedule::Handoff) {
      if (p.retainB)
        retainedColumnHandoff(operand);
      else
        columnHandoff(operand);
      issued = p.accHandoff;
      finishHandoff();
    } else if (p.groups == 2 || p.lastUse)
      load(0);
    int64_t bodySteps = steps - deferredKSteps(p);
    for (int64_t s = twoStep ? 1 : 0; s < bodySteps; ++s) {
      // When a second register group fits, issue its loads before the
      // current MMAs. No barrier is needed within the RVM scoreboard.
      if (byColumn) {
        for (int64_t r = 0; r < rows; ++r)
          operand(A, r, s);
      } else if (!p.lastUse && p.groups == 1)
        load(s);
      else if (p.groups == 2 && s + 1 < steps)
        load(s + 1);
      int64_t begin = s ? 0 : issued;
      bool columnOrder = byColumn || (matrix == MatrixSchedule::Handoff &&
                                      p.retainB && !twoStep && s == 0);
      for (int64_t i = begin; i < rows * cols; ++i) {
        int64_t r = columnOrder ? i % rows : i / cols;
        int64_t c = columnOrder ? i / rows : i % cols;
        if (columnOrder && !byColumn && i >= rows * p.accHandoff) {
          // Preserve the paired leading readers and input-transfer point.
          // Then finish each row, allowing its next A load to precede
          // the independent lower-row readers of the trailing B columns.
          int64_t suffix = i - rows * p.accHandoff;
          int64_t remaining = cols - p.accHandoff;
          r = suffix / remaining;
          c = p.accHandoff + suffix % remaining;
        }
        if (byColumn && !r)
          operand(B, c, s);
        multiply(r, c, s);
        if (p.independent()) {
          issueTransfers(++issued);
          if (p.accHandoff && issued == p.accHandoff)
            finishHandoff();
          // Row-major traversal consumes A[r] at the last column
          // and B[c] at the last row. RVM register ordering protects
          // the WAR edge. Only E2 completion releases the SPM input.
          if (p.lastUse && s + 1 < steps) {
            if (c + 1 == cols)
              operand(A, r, s + 1);
            if (r + 1 == rows)
              operand(B, c, s + 1);
          }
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
    // lastUse has already prepared penultimate A and B. The other A
    // group can also retain the final step now that its readers are done.
    if (twoStep)
      for (int64_t r = 0; r < rows; ++r)
        operand(A, r, steps - 1);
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
    bool release = !last && p.mode != "merge-ab-drain" && earlyInputDrain;
    compute(panel % p.depth, first, release);
    // In the opt-in merged schedule, the *next* panel's m.wfe and ordered
    // acknowledgement subsume this drain for the sole RVM reader.
    if (!last && p.mode != "merge-ab-drain" && !release)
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
      // Input DMA does not read the matrix configuration. For a short
      // pair, hide configuration behind the first transfers.
      bool dmaFirst = unrollOutputPair(l);
      if (!dmaFirst)
        add("rvm.config");
      startTile();
      if (dmaFirst)
        add("rvm.config");
    });
    bool split = p.inputEvents == "split";
    if (split)
      wait(SeedReady);
    else
      wait(InputsReady, 3);
    if (p.accHandoff) {
      if (matrix != MatrixSchedule::Handoff)
        handoff();
    } else if (p.interleaveCD) {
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
    if (!p.interleaveCD && !p.accHandoff) {
      accumulators(D);
      drain();
    }
    // There is no further iteration to consume either outstanding event.
    // Even a two-tile grid has a D(t-1) here, but no guard -2 ever ran.
    tile(2, [&] {
      bool delay = matrix == MatrixSchedule::LateWriteback;
      if (!delay)
        wait(Written);
      bool twoStep = deferredKSteps(p) == 2;
      bool columnTail =
          matrix == MatrixSchedule::Handoff && p.retainB && !twoStep;
      if (twoStep)
        twoStepTail();
      else if (columnTail)
        oneStepColumnTail();
      else if (p.accHandoff)
        for (int64_t r = 0; r < rows; ++r)
          for (int64_t c = 0; c < cols; ++c)
            multiply(r, c, p.tk / Target::mmaK - 1);
      if (p.interleaveCD || p.accHandoff) {
        if (!twoStep && !columnTail)
          accumulators(D);
        // D(t) and D(t-1) have disjoint SPM slots. Keep the old E3
        // bound until the final stores issue, before reusing its DMA.
        if (delay)
          wait(Written);
        drain();
      }
      wait(Drained);
      writeback();
      wait(Written);
    });
  }

  void run(SoftwarePipeline swPipeline) {
    p.program.clear();
    if (!p.m || !p.n)
      return;
    if (p.independent())
      return independentTiles();
    if (p.inter())
      return crossTile();
    add("rvm.config");
    // E0 and descriptors A/B are independent of E1 and descriptor C.
    // Submit the first panel while C is in flight. Both consumers still
    // wait for their own complete handshake before loading from SPM.
    int64_t panels = l.panels();
    bool overlapSeed =
        swPipeline != SoftwarePipeline::Off && p.depth > 1 && panels != 0;
    seed();
    if (overlapSeed)
      prefetch(0);
    wait(SeedReady);
    accumulators(C);
    if (panels) {
      if (!overlapSeed)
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

// Two synchronization groups, each with one or two independently addressable
// K256 transfers per operand. The guards keep the stream compact across
// both the M backedge and the transition to a new N stripe.
struct PanelScheduler : Scheduler {
  enum Signal {
    LowFull,
    HighFull,
    DStored,
    HighEmpty,
    LowEmpty,
    CFull,
    VectorDone = 7
  };

  bool early, byColumn;
  PanelScheduler(BDLPlan &plan, bool earlyArrival, bool columnTail)
      : Scheduler(plan, WaitPlacement::Original), early(earlyArrival),
        byColumn(columnTail) {}

  void confirm(Signal id) {
    Instruction &w = add("event.wait", id);
    w.first = id == LowFull || id == HighFull;
    w.count = w.first ? 2 * l.panelsPerGroup() : 1;
    if (p.joinCProduct && id == HighEmpty)
      w.count = 2;
    add("event.clear", id);
    add("event.ack", id);
    add("event.unbind", id);
  }

  void arrive(Signal id) {
    add("event.bind", id);
    add(id == VectorDone ? "rvv.arrive" : "rvm.arrive", id);
  }

  void inputs(Signal id) {
    add("event.bind", id);
    int64_t count = l.panelsPerGroup();
    int64_t first = id == LowFull ? 0 : count;
    auto group = [&](Descriptor role) {
      for (int64_t panel = first; panel < first + count; ++panel)
        dma(role, id, role == A ? l.a(panel) : l.b(panel), panel);
    };
    group(p.bFirst ? B : A);
    group(p.bFirst ? A : B);
  }

  // M0,1 and M6,7 alternate as A. Each M2..5 value has two readers,
  // issued consecutively so its next B load can follow without a barrier.
  void load(Descriptor role, int64_t step, int64_t index) {
    int64_t k = step * Target::mmaK;
    int64_t panel = k / p.tk;
    int64_t base = role == A ? l.a(panel) : l.b(panel);
    int64_t width = role == A ? Target::mmaM : Target::mmaN;
    int64_t reg = role == A ? 6 * (step % 2) + index : 2 + index;
    memory(role, reg, base + index * width * p.tk + k % p.tk, p.tk);
  }

  void product(int64_t step, int64_t row, int64_t col) {
    Instruction &i = add(step ? "rvm.mma" : "rvm.mul");
    i.reg = Target::mRegs + row * cols + col;
    i.lhs = 6 * (step % 2) + row;
    i.rhs = 2 + col;
  }

  void column(int64_t step, int64_t col) {
    for (int64_t row = 0; row < rows; ++row)
      product(step, row, col);
  }

  void computeStep(int64_t step) {
    for (int64_t row = 0; row < rows; ++row)
      load(A, step, row);
    for (int64_t col = 0; col < cols; ++col) {
      load(B, step, col);
      // E4 orders the last low-group SPM read, not its register users.
      if (early && step + 1 == p.k / Target::mmaK / 2 && col + 1 == cols)
        arrive(LowEmpty);
      column(step, col);
    }
  }

  void store(int64_t row, int64_t col) {
    int64_t offset = row * Target::mmaM * p.tn + col * Target::mmaN;
    memory(D, Target::mRegs + row * cols + col, l.product() + 4 * offset,
           4 * p.tn);
  }

  // K0 of the successor can start as soon as its Accs are captured in
  // stores. Keep one extra column of stores ahead of the new multiplies.
  // In the final iteration all successor guards are false.
  void handoff() {
    store(0, 0);
    tile(1, [&] { load(A, 0, 0); });
    store(1, 0);
    tile(1, [&] { load(A, 0, 1); });
    for (int64_t col = 0; col < cols; ++col) {
      tile(1, [&] { load(B, 0, col); });
      if (col + 1 < cols) {
        store(0, col + 1);
        store(1, col + 1);
        if (early && col + 2 == cols)
          productReady();
      }
      tile(1, [&] { column(0, col); });
    }
    if (!early)
      productReady();
  }

  void productReady() {
    // The C transfer has already bound E3 in the joined schedule.
    if (p.joinCProduct)
      add("rvm.arrive", HighEmpty);
    else
      arrive(HighEmpty);
  }

  void confirmSuccessor() {
    if (!p.joinCProduct)
      confirm(CFull);
    tile(1, [&] { confirm(LowFull); });
  }

  // A uses alternating register pairs. Each B column is overwritten only
  // after both of its readers have issued. Retire the previous column
  // while later columns still have independent product work to perform.
  void columnHandoff(int64_t last) {
    auto loadA = [&](int64_t step) {
      for (int64_t r = 0; r < rows; ++r)
        load(A, step, r);
    };
    auto retire = [&](int64_t col) {
      column(last, col);
      for (int64_t r = 0; r < rows; ++r)
        store(r, col);
      if (early && col + 1 == cols)
        productReady();
      tile(1, [&] { load(B, 0, col); });
    };
    confirmSuccessor();
    loadA(last - 1);
    // With retained B, leave one penultimate B load independent of
    // column zero. Both final A rows and B0 then reach the issue port
    // before that nonurgent load. Panel geometry is 2 x 4 microtiles.
    const bool retained = p.reuseBRegisters && rows == 2 && cols == 4;
    for (int64_t c = 0; c < cols - retained; ++c)
      load(B, last - 1, c);
    loadA(last);
    for (int64_t c = 0; c < cols; ++c) {
      column(last - 1, c);
      load(B, last, c);
      if (retained && c == 0)
        load(B, last - 1, cols - 1);
      if (c + 1 == cols)
        for (int64_t r = 0; r < rows; ++r)
          tile(1, [&] { load(A, 0, r); });
      if (c)
        retire(c - 1);
    }
    retire(cols - 1);
    if (retained) {
      // As in retainedColumnHandoff, pair the leading B readers, then
      // consume the suffix by row. Here K0 seeds Acc directly (vector C).
      tile(1, [&] {
        for (int64_t c = 0; c < rows; ++c)
          column(0, c);
        for (int64_t r = 0; r < rows; ++r)
          for (int64_t c = rows; c < cols; ++c)
            product(0, r, c);
      });
    } else {
      for (int64_t c = 0; c < cols; ++c)
        tile(1, [&] { column(0, c); });
    }
    if (!early)
      productReady();
  }

  // One four-row vector chunk per K32 step of the next tile. The final
  // tile emits all eight chunks in its epilogue instead.
  void addC(int64_t chunk) {
    Instruction &i = add("rvv.add");
    i.count = 4 * p.tn;
    int64_t offset = 4 * chunk * i.count;
    i.lhs = l.product() + offset;
    i.rhs = l.c() + offset;
    i.addr = l.d() + offset;
  }

  void submitD() {
    arrive(VectorDone);
    confirm(VectorDone);
    add("event.bind", DStored);
    dma(D, DStored, l.d());
  }

  // A single padded panel per tile. E3 releases the previous product to
  // RVV and its input slots to DMA. E7 releases P before the handoff and
  // D before writeback. All adds own the previous tile except at the end.
  void singlePanel() {
    p.program.clear();
    p.inputsFirst = true;
    p.retireAt = 2 * rows * cols;
    const int64_t steps = p.tk / Target::mmaK, chunks = p.tm / 4;
    tile(0, [&] {
      inputs(LowFull);
      add("rvm.config");
      confirm(LowFull);
      computeStep(0);
    });
    add("event.bind", CFull);
    dma(C, CFull, l.c());
    computeStep(1);
    tile(-1, [&] { confirm(HighEmpty); });
    tile(1, [&] { inputs(LowFull); });
    // Spread the previous tile's vector work over K1 and later steps.
    // Leave the final step for D writeback whenever there is room.
    const int64_t slots = std::max<int64_t>(1, steps - 2);
    for (int64_t k = 1; k < steps; ++k) {
      if (k > 1)
        computeStep(k);
      if (k <= slots)
        tile(-1, [&] {
          for (int64_t chunk = (k - 1) * chunks / slots;
               chunk < k * chunks / slots; ++chunk)
            addC(chunk);
          if (k == slots)
            submitD();
        });
    }
    tile(1, [&] { confirm(LowFull); });
    handoff();
    // D(t-1) and C(t) need only be ready for the next vector addition.
    tile(-1, [&] { confirm(DStored); });
    confirm(CFull);
    tile(2, [&] {
      confirm(HighEmpty);
      for (int64_t chunk = 0; chunk < chunks; ++chunk)
        addC(chunk);
      submitD();
      confirm(DStored);
    });
  }

  void run() {
    p.program.clear();
    p.inputsFirst = true;
    const int64_t lead = std::min<int64_t>(3, p.tk / Target::mmaK);
    p.retireAt = lead * rows * cols;
    tile(0, [&] {
      add("rvm.config");
      inputs(LowFull);
      confirm(LowFull);
      computeStep(0);
    });
    // The handoff issued K0. Retire within the first physical panel.
    for (int64_t k = 1; k < lead; ++k)
      computeStep(k);
    tile(-1, [&] { confirm(HighEmpty); });
    inputs(HighFull);
    if (l.panelsPerGroup() == 1) {
      const int64_t firstAdd = lead, lastAdd = firstAdd + p.tm / 4 - 1;
      // Both panel sizes need all eight vector chunks. In the shorter
      // reduction they span the low/high boundary. C cannot be overwritten
      // until the previous tile's vector reads have completed through E7.
      const int64_t steps = p.k / Target::mmaK, half = steps / 2;
      const bool deferCD = l.panelsPerGroup() == 1;
      for (int64_t k = firstAdd; k < steps; ++k) {
        computeStep(k);
        if (k <= lastAdd)
          tile(-1, [&] {
            addC(k - firstAdd);
            if (k == lastAdd)
              submitD();
          });
        // E4 covers the low half. Issue two high steps before waiting for
        // E4 to reuse the low buffer for the following tile.
        if (k == half - 1) {
          if (!early)
            arrive(LowEmpty);
          confirm(HighFull);
        } else if (k == half + 1) {
          confirm(LowEmpty);
          tile(1, [&] { inputs(LowFull); });
        } else if (k == half + 3) {
          add("event.bind", CFull);
          dma(C, CFull, l.c());
        }
        if (!deferCD && k == steps - 5)
          tile(-1, [&] { confirm(DStored); });
        if (k == steps - 2) {
          if (!deferCD)
            confirm(CFull);
          tile(1, [&] { confirm(LowFull); });
        }
      }
      handoff();
      // With one panel per group the D and C transfers start close to the
      // last K step. Only the next vector add needs D(t-1) drained and C(t)
      // ready. Let the independent stores of P(t) and K0(t+1) issue first.
      if (deferCD) {
        tile(-1, [&] { confirm(DStored); });
        confirm(CFull);
      }
    } else {
      const int64_t steps = p.k / Target::mmaK, half = steps / 2;
      // Spread the previous tile's vector work across the remaining low
      // steps, accounting for narrower panels with fewer matrix steps.
      const int64_t chunks = p.tm / 4;
      const int64_t batch = llvm::divideCeil(chunks, half - lead);
      int64_t next = 0;
      for (int64_t k = lead; k < half; ++k) {
        computeStep(k);
        if (next < chunks)
          tile(-1, [&] {
            for (int64_t r = 0; r < batch && next < chunks; ++r)
              addC(next++);
            if (next == chunks)
              submitD();
          });
      }
      // E4 covers the low half. Its acknowledgement can wait until the
      // following low prefetch, leaving the RVM free to start the high half.
      if (!early)
        arrive(LowEmpty);
      confirm(HighFull);
      const int64_t seedAt = std::min(half + 3, steps - 3);
      const int64_t ackAt = std::max(seedAt, steps - 5);
      for (int64_t k = half; k < steps - (byColumn ? 2 : 0); ++k) {
        computeStep(k);
        if (k == half + 1) {
          confirm(LowEmpty);
          tile(1, [&] { inputs(LowFull); });
        }
        if (k == seedAt) {
          // Neither C nor the product is consumed before confirm(HighEmpty).
          Signal ready = p.joinCProduct ? HighEmpty : CFull;
          add("event.bind", ready);
          dma(C, ready, l.c());
        }
        if (k == ackAt) {
          tile(-1, [&] { confirm(DStored); });
        }
        if (k + 2 == steps) {
          confirmSuccessor();
        }
      }
      if (byColumn)
        columnHandoff(steps - 1);
      else
        handoff();
    }
    tile(2, [&] {
      confirm(HighEmpty);
      for (int64_t chunk = 0; chunk < p.tm / 4; ++chunk)
        addC(chunk);
      submitD();
      confirm(DStored);
    });
  }
};
} // namespace

std::string buddy::bdl::schedule(BDLPlan &plan, bool autoResident,
                                 WaitPlacement placement,
                                 SoftwarePipeline swPipeline, bool earlyArrival,
                                 bool columnTail) {
  // An incoming issue stream records its existing protocol. Reconsider
  // that choice only when constructing a replacement schedule.
  plan.handoffSteps = 1;
  if (plan.gemmSchedule != "auto" && plan.gemmSchedule != "legacy")
    return "expected gemm-schedule=auto or legacy";
  if (plan.kOrder != "forward" && plan.kOrder != "alternating")
    return "expected k-order=forward or alternating";
  if (plan.retainB && plan.kOrder != "alternating")
    return "B register residency requires alternating K traversal";
  if (plan.vectorAdd() && (plan.kOrder != "forward" || plan.retainB))
    return "alternating K traversal requires the matrix handoff schedule";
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
  if (plan.banks != "split" && plan.banks != "compact" &&
      plan.banks != "colored")
    return "expected banks=split, compact or colored";
  if (plan.banks == "colored" && (!plan.independent() || plan.inputStages != 3))
    return "colored SPM requires three independent input stages";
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
  if ((plan.joinCProduct || plan.reuseBRegisters || columnTail) &&
      (!plan.overlap() || plan.tk <= 0 || plan.k / plan.tk != 4))
    return "join-c-product, reuse-b-registers and column-tail require "
           "four-panel overlap";
  if (plan.panelPipeline != "off" && !plan.vectorAdd())
    return "expected panel-pipeline=off, overlap or vector-c";
  if (plan.vectorC()) {
    if (!Layout(plan).supportsVectorC() || plan.independent() ||
        plan.deferDrain || placement != WaitPlacement::Original ||
        swPipeline != SoftwarePipeline::Off)
      return "panel-pipeline=vector-c requires one padded K panel, 32x64 "
             "tiles and no other scheduling overrides";
    PanelScheduler(plan, false, false).singlePanel();
    return verifyPlan(plan);
  }
  if (plan.overlap()) {
    if (!Layout(plan).supportsPanelGroups() || plan.m <= 0 || plan.n <= 0 ||
        plan.m % 32 || plan.n % 64 || (plan.m == 32 && plan.n == 64))
      return "panel-pipeline=overlap requires multiple full 32x64 output "
             "tiles, two or four K256 panels or four K64/K128 panels, "
             "and two equal K groups fitting one bank each";
    if (!plan.nk || !plan.init || plan.inplace || plan.relu)
      return "panel-pipeline=overlap requires NK layout, separate C and D "
             "and no ReLU";
    if (plan.pipeline != "both" || plan.order != "nm" || !plan.resident ||
        plan.mode != "double-buffer" || plan.depth != 2 || plan.groups != 1 ||
        plan.banks != "split" || plan.eventConsumer != "rvv")
      return "panel-pipeline=overlap requires pipeline=both, order=nm, "
             "resident B, double-buffer, depth=2, groups=1, banks=split "
             "and event-consumer=rvv";
    if (plan.independent() || plan.deferDrain ||
        placement != WaitPlacement::Original ||
        swPipeline != SoftwarePipeline::Off)
      return "panel-pipeline=overlap conflicts with independent transfers, "
             "defer-drain, wait placement or software pipelining";
    PanelScheduler(plan, earlyArrival, columnTail).run();
    return verifyPlan(plan);
  }

  // Restrict rows and columns to a power of two for naturally page-aligned
  // 16-row groups. A 256-byte row is the maximum for a 4 KiB translation.
  auto choose = [](int64_t request, int64_t min, int64_t max) {
    while (max > min && max > request)
      max /= 2;
    return max;
  };
  if (plan.independent()) {
    if (swPipeline != SoftwarePipeline::Off)
      return "sw-pipeline conflicts with independent transfer positions";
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
    plan.retireAt = 1;
    // Recompute the issue point on each physical candidate. The previous
    // D slot is independent of the current Acc. Its E3 acknowledgement
    // stays at the original boundary even when submission moves earlier.
    if (plan.inter() && plan.k) {
      switch (swPipeline) {
      case SoftwarePipeline::Off:
        plan.retireAt = std::clamp<int64_t>(retireAt, 1, panelMMAs);
        break;
      case SoftwarePipeline::Early:
        break;
      case SoftwarePipeline::Middle:
        plan.retireAt = (panelMMAs + 1) / 2;
        break;
      case SoftwarePipeline::Late:
        plan.retireAt = panelMMAs;
        break;
      }
    }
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
    // Keep the measured single-step policy when selecting a fresh schedule.
    // Explicit two-step programs remain supported by the verifier and emitter.
    plan.handoffSteps = 1;
    if (plan.kOrder == "alternating") {
      // Restrict the proposal to a complete K panel whose handoff has
      // enough independent body work before its final two K steps.
      Layout layout(plan);
      int64_t steps = plan.tk / Target::mmaK;
      int64_t body =
          (plan.tm / Target::mmaM) * (plan.tn / Target::mmaN) * (steps - 2);
      if (matrixSchedule(plan) != MatrixSchedule::Handoff ||
          layout.innerTiles() < 2 || plan.k != plan.tk || steps < 3 ||
          deferredKSteps(plan) != 1)
        return "alternating K traversal requires a complete handoff panel "
               "and multiple M blocks per stripe";
      for (int64_t point : {plan.drainAt, plan.prefetchAt, plan.writebackAt,
                            plan.writebackWaitAt})
        if (point <= plan.accHandoff || point > body)
          return "alternating K traversal requires transfer positions "
                 "before the final two K steps";
    }
    Scheduler scheduler(plan, placement);
    scheduler.earlyInputDrain = earlyArrival && plan.inter() &&
                                !plan.independent() && !plan.deferDrain &&
                                plan.eventConsumer == "rvv";
    scheduler.run(swPipeline);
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

bool buddy::bdl::selectAutomaticGemmSchedule(BDLPlan &plan, bool autoResident) {
  if (plan.gemmSchedule != "auto" || !(plan.overlap() || plan.independent()))
    return false;
  BDLPlan candidate = plan;
  if (!schedule(candidate, autoResident).empty())
    return false;
  // Adjacent M blocks can inherit the last B payload by alternating
  // complete K panels. Keep the proven forward candidate on failure.
  if (candidate.k == candidate.tk && Layout(candidate).innerTiles() > 1 &&
      matrixSchedule(candidate) == MatrixSchedule::Handoff) {
    BDLPlan retained = candidate;
    retained.kOrder = "alternating";
    retained.retainB = true;
    if (schedule(retained, autoResident).empty())
      candidate = std::move(retained);
  }
  plan = std::move(candidate);
  return true;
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
  int64_t bLoads = 0;
  int64_t active = tiles, first = l.outerTiles();
  bool prologue = false;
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
      prologue = i.delta == 0;
      if (p.vectorAdd() && i.delta == 2)
        tail = pc;
      const bool here = i.delta == 0 || i.delta == 2;
      active = here ? 1 : tiles - (i.delta == -2 ? 2 : 1);
      const int64_t lo = i.delta == 1 ? 1 : i.delta == 2 ? tiles - 1 : 0;
      first = divideCeil(lo + active, l.innerTiles()) -
              divideCeil(lo, l.innerTiles());
    } else if (i.op == "tile.end") {
      if (p.vectorAdd() && prologue) {
        // K0 is peeled into the first tile guard. Each steady iteration
        // consumes the other steps and hands K0 to any successor.
        steady = pc + 1;
        repetitions = tiles;
      }
      prologue = false;
      active = tiles;
      first = l.outerTiles();
    } else if (i.op == "repeat.begin") {
      steady = pc;
      repetitions = factor = i.count;
    } else if (i.op == "repeat.end") {
      tail = pc + 1;
      factor = 1;
    } else if (!p.vectorAdd() && steady == end &&
               ((i.op == "event.wait" && i.id == InputsReady) ||
                i.op == "rvm.store")) {
      steady = tail = pc;
    }
    if (i.op == "rvm.mma" || i.op == "rvm.mul")
      mma += factor * active;
    if (i.op == "rvm.load" && i.role == "B")
      bLoads += factor * (i.first ? first : active);
    if (i.op == "event.wait" || i.op == "rvv.fence")
      sync += factor * active;
    if (i.op == "dma.load" || i.op == "dma.store") {
      int64_t size = i.desc == A   ? l.aBytes()
                     : i.desc == B ? l.bBytes()
                                   : l.cdBytes();
      int64_t transfers = i.first ? first : active;
      // A is populated once by the prologue. Every later stripe starts
      // with the same physical generation, so only B and C need a DMA.
      if (p.pinFirstA && i.role == "A" && !prologue)
        transfers -= first;
      bytes += factor * size * transfers;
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
  if (p.pinFirstA)
    spm += l.aBytes();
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
    if (p.vectorAdd()) {
      allocation("P", 0, l.product(), l.cdBytes());
      spm += l.cdBytes();
    }
    for (int64_t s = 0; s < l.cSlots(); ++s)
      allocation("C", s, l.c(s), l.cdBytes());
    for (int64_t s = 0; s < slots; ++s) {
      allocation("A", s, l.a(s), l.aBytes());
      allocation("B", s, l.b(s), l.bBytes());
    }
    if (p.pinFirstA)
      allocation("A", slots, l.pinnedA(), l.aBytes());
    for (int64_t s = 0; s < l.outputSlots(); ++s)
      allocation("D", s, l.d(s), l.cdBytes());
  }
  int64_t rows = p.tm / Target::mmaM, cols = p.tn / Target::mmaN;
  int64_t registers = 0;
  for (const auto &i : p.program)
    if (i.op == "rvm.load" && (i.role == "A" || i.role == "B"))
      registers = std::max(registers, i.reg + 1);
  json::Object resources{
      {"spm", std::move(buffers)},
      {"m_registers", registers},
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
  if (p.retainB)
    stats["matrix_load_b"] = bLoads;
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
  if (p.gemmSchedule != "legacy")
    result["gemm_schedule"] = p.gemmSchedule;
  if (p.kOrder != "forward")
    result["k_order"] = p.kOrder;
  if (p.retainB)
    result["retain_b"] = true;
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
      if (p.directCD)
        result["direct_cd"] = true;
      if (p.pinFirstA)
        result["pin_first_a"] = true;
      if (p.lastUse)
        result["last_use"] = true;
      if (p.accHandoff)
        result["acc_handoff"] = p.accHandoff;
      if (p.handoffSteps != 1)
        result["handoff_steps"] = p.handoffSteps;
    }
    if (p.eventConsumer != "rvm")
      result["event_consumer"] = p.eventConsumer;
    if (p.vectorAdd())
      result["panel_pipeline"] = p.panelPipeline;
    if (p.reuseBRegisters)
      result["reuse_b_registers"] = true;
    if (p.joinCProduct)
      result["join_c_product"] = true;
    if (p.deferDrain)
      result["defer_drain"] = true;
  }
  if (p.hoistZeroSlice)
    result["hoist_zero_slice"] = true;
  os << json::Value(std::move(result)) << '\n';
}
