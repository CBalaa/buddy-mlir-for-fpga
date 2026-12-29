//===- BDLPanelVerify.cpp - Verify the overlapping panel pipeline --------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "BDL/BDLPlan.h"
#include "llvm/ADT/StringRef.h"
#include <optional>

using namespace buddy::bdl;
using llvm::StringRef;

namespace {
using Target = BDLTargetInfo;

enum Channel { Low, High, Written, Product, LowRead, Seed, Reserved, Added };

// Bind and retire one generation per output on each channel. For a matrix
// arrival prefix is the last issued matrix memory operation at arrival time.
struct Event {
  int64_t completed = 0, prefix = 0;
  unsigned arrivals = 0;
  bool bound = false;
};

struct Input {
  int64_t owner = -1, lastRead = 0;
};

struct Operand {
  int64_t tile = -1, index = 0, step = 0;
  bool isB = false;
  unsigned readers = 0;
};

struct Accumulator {
  int64_t tile = 0;
  uint32_t steps = 0;
};

// The loop carries live matrix registers and events. Follow all iterations,
// including the stripe transition, with one physical state shared by all tiles.
struct PanelVerifier {
  const BDLPlan &p;
  Layout layout;
  const int64_t inner, tiles;
  Event events[8];
  Input inputs[2][4];
  Operand operands[Target::mRegs];
  Accumulator acc[Target::accRegs];
  int64_t issued = 0, retired = 0, products = 0;
  int64_t inputGroup = -1, port = -1;
  StringRef required;
  unsigned stored = 0, added = 0;
  bool configured = false;

  explicit PanelVerifier(const BDLPlan &p)
      : p(p), layout(p), inner(layout.innerTiles()), tiles(layout.tiles()) {}

  std::string dma(const Instruction &i, int64_t tile) {
    if (i.desc < 0 || i.desc > 3 || i.role.size() != 1 ||
        i.role[0] != "ABCD"[i.desc] || (i.op == "dma.store") != (i.desc == 3) ||
        i.first != (i.desc == 1))
      return "DMA descriptor role, direction or resident guard mismatch";
    if (i.panel < 0 || i.panel >= (i.desc < 2 ? 4 : 1))
      return "DMA panel outside packed tensor";
    int64_t id = i.desc < 2 ? i.panel / 2 : (i.desc == 2 ? Seed : Written);
    Event &e = events[id];
    if (i.id != id || !e.bound || e.completed != tile)
      return "DMA must produce the bound event for its tile";
    if (i.desc >= 2) {
      if (e.arrivals || i.addr != (i.desc == 2 ? layout.c() : layout.d()))
        return "duplicate or misplaced C/D transfer";
      // The single C buffer is reusable only when RVV has finished reading
      // it. The same arrival makes all rows of the new D visible to DMA.
      if (events[Added].completed != tile + (i.desc == 3))
        return "C/D DMA before vector completion";
      ++e.arrivals;
      return {};
    }
    bool b = i.desc == 1, head = tile % inner == 0;
    if (i.addr != (b ? layout.b(i.panel) : layout.a(i.panel)))
      return "input DMA outside assigned SPM panel";
    if (b && !head)
      return {};
    // The same immutable descriptor can serve two disjoint subpanels of a
    // group. Both launches must be acknowledged before the next group.
    if (inputGroup != -1 && inputGroup != id)
      return "DMA descriptor reused across outstanding input groups";
    inputGroup = id;
    if (e.arrivals >= (head ? 4u : 2u) ||
        b != (head && ((e.arrivals < 2) == p.bFirst)) ||
        i.panel % 2 != e.arrivals % 2)
      return "input group repeats or skips a panel or violates b_first";
    Input &slot = inputs[i.desc][i.panel];
    if (slot.lastRead > retired)
      return "SPM overwrite before matrix readers completed";
    slot = {tile, 0};
    ++e.arrivals;
    return {};
  }

  std::string event(const Instruction &i, int64_t tile) {
    if (i.id < 0 || i.id >= 8 || i.id == Reserved)
      return "event outside allocated panel channels";
    Event &e = events[i.id];
    if (e.completed != tile)
      return "wrong event generation";
    if (i.op == "event.bind") {
      if (e.bound)
        return "event rebound before unbind";
      e.bound = true;
      return {};
    }
    if (!e.bound)
      return "use of unbound event";
    if (i.op == "rvm.arrive") {
      if ((i.id != Product && i.id != LowRead) || e.arrivals)
        return "invalid matrix arrival";
      if (i.id == Product) {
        if (stored != 0xff)
          return "matrix arrival before all product stores";
        // This E3 consumes exactly one tile's stores. E3 may be rebound
        // before RVV releases the old product buffer through E7.
        stored = 0;
      }
      e.prefix = issued;
      ++e.arrivals;
    } else if (i.op == "rvv.arrive") {
      if (i.id != Added || e.arrivals || added != 0xff)
        return "vector arrival before all rows or duplicate arrival";
      ++e.arrivals;
    } else if (i.op == "event.wait") {
      bool full = i.id == Low || i.id == High;
      if (i.first != full || i.count != (full ? 4 : 1) ||
          i.count - (full && tile % inner ? 2 : 0) != e.arrivals)
        return "incorrect event arrival count or missing producer";
      if (i.id == Product && tile + 1 < tiles &&
          products != (tile + 1) * 256 + p.retireAt)
        return "product wait disagrees with retire_at";
      port = i.id;
      required = "event.clear";
    } else if (required.empty()) {
      return "event control without a wait";
    } else if (i.op == "event.clear") {
      required = "event.ack";
    } else if (i.op == "event.ack") {
      required = "event.unbind";
    } else if (i.op == "event.unbind") {
      // Later reads, even from the same resident B panel, have larger
      // indices. Confirming an older arrival cannot release those readers.
      if (i.id == Product || i.id == LowRead)
        retired = std::max(retired, e.prefix);
      if (i.id == Low || i.id == High)
        inputGroup = -1;
      if (i.id == Added)
        added = 0;
      e = {tile + 1};
      required = {};
      port = -1;
    }
    return {};
  }

  std::string load(const Instruction &i, int64_t tile) {
    if (i.reg < 0 || i.reg >= Target::mRegs ||
        (i.role != "A" && i.role != "B") || i.stride != p.tk ||
        i.addr < Target::engineBase || i.addr % Target::mmaK)
      return "invalid matrix load register, role, alignment or stride";
    Operand &dest = operands[i.reg];
    if (dest.readers)
      return "overwriting a live matrix register";
    bool b = i.role == "B";
    for (int panel = 0; panel < 4; ++panel) {
      int64_t offset = i.addr - (b ? layout.b(panel) : layout.a(panel));
      if (offset < 0 || offset >= (b ? layout.bBytes() : layout.aBytes()))
        continue;
      // 16 rows at stride 256 fit one page if the first row is aligned
      // to its 16-row group. The column offset selects a 32-byte slice.
      if (offset / p.tk % Target::mmaM)
        return "matrix load crosses a page";
      Input &slot = inputs[b][panel];
      if (events[panel / 2].completed != tile + 1 ||
          slot.owner != (b ? tile - tile % inner : tile))
        return "matrix load before input completion or wrong generation";
      slot.lastRead = ++issued;
      dest = {tile, offset / p.tk / Target::mmaM,
              (panel * p.tk + offset % p.tk) / Target::mmaK, b,
              b ? 0x3u : 0xfu};
      return {};
    }
    return "matrix load outside input panels";
  }

  std::string multiply(const Instruction &i, int64_t tile) {
    if (i.lhs < 0 || i.lhs >= Target::mRegs || i.rhs < 0 ||
        i.rhs >= Target::mRegs)
      return "matrix operand outside register file";
    auto &a = operands[i.lhs], &b = operands[i.rhs];
    if (a.isB || !b.isB || a.tile != tile || b.tile != tile ||
        a.step != b.step || i.reg != Target::mRegs + 4 * a.index + b.index)
      return "matrix operand, K step or destination mismatch";
    Accumulator &out = acc[i.reg - Target::mRegs];
    // The dot products cover K32 steps 0..31 exactly once. The unsigned
    // single-bit shift also handles step 31 without a full-width shift.
    uint32_t step = uint32_t{1} << a.step;
    if (out.tile != tile || out.steps != step - 1 ||
        (i.op == "rvm.mul") != (a.step == 0) ||
        !(a.readers & (1u << b.index)) || !(b.readers & (1u << a.index)))
      return "invalid Acc handoff, K coverage or matrix register lifetime";
    out.steps |= step;
    a.readers &= ~(1u << b.index);
    b.readers &= ~(1u << a.index);
    ++products;
    return {};
  }

  std::string store(const Instruction &i, int64_t tile) {
    if (i.role != "D" || i.stride != p.tn * 4 || i.reg < Target::mRegs ||
        i.reg >= Target::mRegs + Target::accRegs)
      return "invalid product store";
    int64_t reg = i.reg - Target::mRegs;
    int64_t offset =
        reg / 4 * Target::mmaM * i.stride + reg % 4 * Target::mmaN * 4;
    Accumulator &src = acc[reg];
    if (i.addr != layout.product() + offset || src.tile != tile ||
        src.steps != UINT32_MAX || events[Added].completed != tile)
      return "product store before K completion or vector release, or wrong "
             "address";
    stored |= 1u << reg;
    src = {tile + 1, 0};
    ++issued;
    return {};
  }

  std::string add(const Instruction &i, int64_t tile) {
    if (events[Product].completed != tile + 1 ||
        events[Seed].completed != tile + 1 ||
        events[Written].completed != tile || events[Added].completed != tile)
      return "vector add before product, C or D buffer is ready";
    // Each chunk is four rows of 64 i32 elements. Check all three
    // addresses against the same row group and add C exactly once.
    if (i.count != 256 || i.addr < layout.d() ||
        i.addr >= layout.d() + layout.cdBytes())
      return "invalid vector add size or destination";
    int64_t offset = i.addr - layout.d();
    if (offset % 1024 || i.lhs != layout.product() + offset ||
        i.rhs != layout.c() + offset || (added & (1u << (offset / 1024))))
      return "wrong or duplicate vector add row group";
    added |= 1u << (offset / 1024);
    return {};
  }

  std::string issue(const Instruction &i, int64_t tile) {
    StringRef op = i.op;
    if (!required.empty() && (op != required || i.id != port))
      return "incomplete event handshake, expected " + required.str();
    if (!configured) {
      if (op != "rvm.config")
        return "missing initial RVM configuration";
      configured = true;
      return {};
    }
    if (op.starts_with("event.") || op == "rvm.arrive" || op == "rvv.arrive")
      return event(i, tile);
    if (op == "dma.load" || op == "dma.store")
      return dma(i, tile);
    if (op == "rvm.load")
      return load(i, tile);
    if (op == "rvm.mul" || op == "rvm.mma")
      return multiply(i, tile);
    if (op == "rvm.store")
      return store(i, tile);
    if (op == "rvv.add")
      return add(i, tile);
    return "unexpected instruction in panel pipeline";
  }

  std::string run() {
    for (int64_t t = 0; t < tiles; ++t) {
      std::optional<int64_t> guard;
      for (auto [pc, i] : llvm::enumerate(p.program)) {
        if (i.op == "tile.begin") {
          if (guard || port >= 0 || i.delta < -1 || i.delta > 2 ||
              pc + 1 == p.program.size() || p.program[pc + 1].op == "tile.end")
            return "invalid panel tile guard or interrupted handshake";
          guard = i.delta;
        } else if (i.op == "tile.end") {
          if (!guard || port >= 0)
            return "unmatched panel tile guard or interrupted handshake";
          guard.reset();
        } else if ((guard == 0 && t) || (guard == 2 && t + 1 != tiles) ||
                   (guard == 1 && t + 1 == tiles) || (guard == -1 && !t)) {
          continue;
        } else {
          int64_t owner = t + (guard == 1) - (guard == -1);
          if (auto error = issue(i, owner); !error.empty())
            return "panel tile " + std::to_string(t) + " issue " +
                   std::to_string(pc) + " (" + i.op + "): " + error;
        }
      }
      if (guard || port >= 0)
        return "incomplete panel tile or event handshake";
    }
    for (auto [id, e] : llvm::enumerate(events))
      if (id != Reserved && (e.bound || e.completed != tiles))
        return "incomplete panel event or missing final writeback";
    for (const Operand &operand : operands)
      if (operand.readers)
        return "return with live matrix operands";
    if (retired != issued || products != tiles * 256)
      return "incomplete matrix computation or outstanding readers";
    return {};
  }
};
} // namespace

std::string buddy::bdl::verifyPanelPipeline(const BDLPlan &p) {
  return PanelVerifier(p).run();
}
