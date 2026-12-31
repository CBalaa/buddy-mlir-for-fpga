//===- BDLToC.cpp - Translate a verified BDL issue stream to C ----------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "BDL/BDLPlan.h"
#include "mlir/Tools/mlir-translate/Translation.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace buddy::bdl;

namespace {
// Each tile scope selects its own DMA coordinates and SPM parity. The
// surrounding loop visits the whole grid, including the wrap from the end
// of one stripe to the start of the next. No runtime div/rem is necessary.
struct TileLoop {
  const Layout layout;
  const char outer, inner;
  llvm::raw_ostream &os;
  bool guarded = false, relative = false;
  int64_t parity = 0, relativeDirection = 0;
  unsigned indent = 6;

  TileLoop(const BDLPlan &p, llvm::raw_ostream &os)
      : layout(p), outer(p.order[0]), inner(p.order[1]), os(os) {}

  bool stationary(char role) const {
    return layout.p.resident && role == layout.p.residentRole();
  }

  int64_t base(char role, int64_t slot) const {
    if (role == 'A')
      return layout.a(slot);
    if (role == 'B')
      return layout.b(slot);
    return layout.c(slot);
  }

  // Encode the three verified addresses as a linear increment with an
  // optional exception for slot 2. B uses a different bank order from A.
  void selectBase(char role, StringRef phase) {
    int64_t a = base(role, 0), b = base(role, 1), c = base(role, 2);
    os << "(";
    if (c - b != b - a)
      os << phase << " == 2 ? " << c << " : ";
    os << a << " + " << phase << " * " << b - a << ")";
  }

  void inputBases(bool stripe) {
    if (layout.p.banks != "colored")
      return;
    for (char role : {'A', 'B', 'C'}) {
      if (stationary(role) != stripe)
        continue;
      os.indent(stripe ? 4 : 6) << "const uintptr_t base" << role << " = ";
      if (layout.p.pinFirstA && role == 'A')
        os << "m == 0 ? " << layout.pinnedA() << " : ";
      selectBase(role, stripe ? "stripe" : "stage");
      os << ";\n";
    }
  }

  void open() {
    auto loop = [&](char idx, int64_t count) {
      os << "for (uintptr_t " << idx << " = 0; " << idx << " < " << count
         << "; ++" << idx << ") {\n";
    };
    // Carry the three-stage input rotation across stripe boundaries. A
    // resident operand advances once per stripe instead of once per tile.
    if (layout.p.inputStages == 3) {
      os << "  uintptr_t stage = 0;\n";
      if (layout.p.resident)
        os << "  uintptr_t stripe = 0;\n";
    }
    os.indent(2);
    loop(outer, layout.outerTiles());
    if (layout.p.inputStages == 3 && layout.p.resident)
      os << "    const uintptr_t next_stripe = stripe == 2 ? 0 : stripe + 1;\n";
    inputBases(true);
    if (unrollOutputPair(layout))
      os.indent(4) << "#pragma GCC unroll " << layout.innerTiles() << "\n";
    os.indent(4);
    loop(inner, layout.innerTiles());
    if (layout.p.inputStages == 3)
      os << "      const uintptr_t next_stage = stage == 2 ? 0 : stage + 1;\n";
    inputBases(false);
    if (layout.p.kOrder == "alternating" || layout.p.reuseBRegisters)
      os << "      const uintptr_t k_flip = (m & 1) ? "
         << layout.p.tk - BDLTargetInfo::mmaK << " : 0;\n";
    if (layout.p.inter() && !layout.p.overlap())
      os << "      const uintptr_t parity = (" << outer << " * "
         << layout.innerTiles() << " + " << inner << ") & 1;\n";
  }

  void close() {
    if (layout.p.inputStages == 3)
      os << "      stage = next_stage;\n";
    os << "    }\n";
    if (layout.p.inputStages == 3 && layout.p.resident)
      os << "    stripe = next_stripe;\n";
    os << "  }\n";
  }

  // Ztt register numbers are immediate fields. Specialize the entire issue
  // stream once per Acc bank so only a single parity test is needed per tile.
  void beginBody(int64_t group) {
    parity = group;
    if (layout.p.accGroups == 2) {
      os << (group == 0 ? "      if (!parity) {\n" : "      } else {\n");
      indent = 8;
    }
  }

  int64_t reg(const Instruction &i) const {
    return layout.reg(i, parity ^ relative);
  }

  void begin(int64_t delta) {
    guarded = true;
    relative = delta == 1 || delta == -1;
    relativeDirection = relative ? delta : 0;
    auto last = layout.innerTiles() - 1;
    os.indent(indent) << "if (";
    if (delta == 0)
      os << "!m && !n";
    else if (delta == -2)
      // The t-2 guard only acknowledges an outstanding E3. It never
      // addresses a buffer or uses DMA coordinates.
      os << "(" << outer << " * " << layout.innerTiles() << " + " << inner
         << ") & ~(uintptr_t)1";
    else if (delta == -1)
      os << "m || n";
    else {
      os << outer << (relative ? " != " : " == ") << layout.outerTiles() - 1
         << (relative ? " || " : " && ") << inner
         << (relative ? " != " : " == ") << last;
    }
    os << ") {\n";
    if (!relative)
      return;
    bool next = delta > 0;
    os.indent(indent + 2) << "const uintptr_t wrap = " << inner
                          << " == " << (next ? last : 0) << ";\n";
    os.indent(indent + 2) << "const uintptr_t tile_" << inner << " = wrap ? "
                          << (next ? 0 : last) << " : " << inner
                          << (next ? " + 1" : " - 1") << ";\n";
    os.indent(indent + 2) << "const uintptr_t tile_" << outer << " = " << outer
                          << (next ? " + wrap" : " - wrap") << ";\n";
    // A guarded wait on its own does not use either coordinate.
    os.indent(indent + 2) << "(void)tile_m; (void)tile_n;\n";
  }

  void end() {
    guarded = relative = false;
    relativeDirection = 0;
    os.indent(indent) << "}\n";
  }

  StringRef coord(char axis) const {
    if (axis == 'm')
      return relative ? "tile_m" : "m";
    return relative ? "tile_n" : "n";
  }

  void vectorAddress(const char *role, int64_t addr) {
    Instruction operand;
    operand.role = role;
    operand.addr = addr;
    address(operand);
  }

  // Keep current-tile K address calculation beside the hardware issue.
  // Relative-tile formulas and offsets outside xori's range retain address().
  bool xorKLoad(const Instruction &i) const {
    // The four-panel proof already mirrors B slots and A DMA coordinates.
    // Emit only the intra-panel flip here, and keep successor addresses
    // relative to their own row and stripe, including an odd-height wrap.
    if (layout.p.reuseBRegisters)
      return !relative && i.op == "rvm.load" &&
             (i.role == "A" || i.role == "B") && i.addr % layout.p.tk <= 2047;
    if (relative || layout.p.inputStages != 3 || layout.p.banks != "colored" ||
        layout.p.kOrder != "alternating" || i.op != "rvm.load" ||
        (i.role != "A" && i.role != "B"))
      return false;
    int64_t offset = i.addr - base(i.role[0], 0);
    int64_t kOffset = offset % layout.p.tk;
    return kOffset >= 0 && kOffset <= 2047;
  }

  void xorKAddress(const Instruction &i) {
    if (layout.p.reuseBRegisters) {
      int64_t offset = i.addr % layout.p.tk;
      panelBase(i, offset);
      os << ", k_flip, " << offset;
      return;
    }
    int64_t offset = i.addr - base(i.role[0], 0);
    int64_t kOffset = offset % layout.p.tk;
    os << "base" << i.role << " + " << offset - kOffset << ", k_flip, "
       << kOffset;
  }

  void panelBase(const Instruction &i, int64_t offset) {
    os << "(" << i.addr - offset;
    if (i.role == "B") {
      if (i.op == "rvm.load")
        os << " ^ ((" << coord('m') << " & 1) * " << (layout.b(0) ^ layout.b(3))
           << ")";
      // Protect the final reversed reads when crossing even-height stripes.
      if (layout.innerTiles() % 2 == 0)
        os << " ^ ((" << coord('n') << " & 1) * " << BDLTargetInfo::bankSize
           << ")";
    }
    os << ")";
  }

  void address(const Instruction &i) {
    if (layout.p.reuseBRegisters && (i.role == "A" || i.role == "B")) {
      bool load = i.op == "rvm.load";
      int64_t offset = load ? i.addr % layout.p.tk : 0;
      if (load)
        os << "(";
      panelBase(i, offset);
      if (load)
        os << " + (" << offset << " ^ ((" << coord('m') << " & 1) * "
           << layout.p.tk - BDLTargetInfo::mmaK << ")))";
      return;
    }
    // Three-stage input addresses follow the selected tile direction.
    // Resident operands change stripe only when the inner coordinate wraps.
    // Current colored loads share their per-tile or per-stripe base.
    if (layout.p.inputStages == 3 &&
        (i.role == "A" || i.role == "B" || i.role == "C")) {
      StringRef stage = relative ? "next_stage" : "stage";
      if (relativeDirection < 0)
        stage = "(stage == 0 ? 2 : stage - 1)";
      if (stationary(i.role[0])) {
        stage = relative ? "(wrap ? next_stripe : stripe)" : "stripe";
        if (relativeDirection < 0)
          stage = "(wrap ? (stripe == 0 ? 2 : stripe - 1) : stripe)";
      }
      if (layout.p.banks == "colored") {
        char role = i.role[0];
        if (relative)
          selectBase(role, stage);
        else
          os << "base" << role;
        int64_t offset = i.addr - base(role, 0);
        if (layout.p.kOrder == "alternating" && i.op == "rvm.load" &&
            (role == 'A' || role == 'B')) {
          int64_t kOffset = offset % layout.p.tk;
          os << " + " << offset - kOffset << " + (" << kOffset << " ^ ";
          if (relative)
            os << "((" << coord('m') << " & 1) ? "
               << layout.p.tk - BDLTargetInfo::mmaK << " : 0)";
          else
            os << "k_flip";
          os << ")";
        } else if (offset || i.op == "rvm.load") {
          os << " + " << offset;
        }
        return;
      }
      if (i.role == "C") {
        os << i.addr << " + " << stage << " * " << layout.cdBytes();
        return;
      }
      os << "(" << stage << " == 2 ? " << layout.address(i, 2, 2) << " : "
         << i.addr << " + " << stage << " * " << layout.slotStep() << ")";
      return;
    }
    // Layout defines how an address in the even slot is transformed for
    // the opposite parity. Single-panel resident data rotates by stripe.
    int64_t even = layout.address(i, 0, 0);
    int64_t byTile = layout.address(i, 1, 0);
    int64_t byStripe = layout.address(i, 0, 1);
    if (byTile != even)
      os << "(parity ? " << (relative ? even : byTile) << " : "
         << (relative ? byTile : even) << ")";
    else if (byStripe != even)
      os << "((" << coord(outer) << " & 1) ? " << byStripe << " : " << even
         << ")";
    else
      os << even;
  }
};

// Split only a complete, verified tile-zero producer group. Its constant
// addresses and coordinates allow the input transfers to start before the
// main function prepares its loop state. Other schedules retain their output.
size_t initialProducerGroupEnd(const BDLPlan &p) {
  if (matrixSchedule(p) != MatrixSchedule::Handoff || deferredKSteps(p) != 1 ||
      p.program.empty() || p.program.front().op != "tile.begin" ||
      p.program.front().delta != 0)
    return 0;
  bool config = false, bind = false, dma = false;
  for (size_t index = 1; index < p.program.size(); ++index) {
    const Instruction &i = p.program[index];
    if (i.op == "tile.end") {
      if (config && bind && dma && index + 1 < p.program.size() &&
          p.program[index + 1].op == "event.wait")
        return index + 1;
      return 0;
    }
    if (i.op == "rvm.config") {
      if (config || bind || dma)
        return 0;
      config = true;
    } else if (i.op == "event.bind") {
      if (!config || dma)
        return 0;
      bind = true;
    } else if (i.op == "dma.load") {
      if (!config || !bind || (i.role != "A" && i.role != "B" && i.role != "C"))
        return 0;
      dma = true;
    } else {
      return 0;
    }
  }
  return 0;
}

// Keep the public entry point within the caller's complete-kernel timing.
// The noinline body preserves the input-first boundary through C compilation.
void emitInitialProducerGroup(const BDLPlan &p, size_t end,
                              llvm::raw_ostream &os) {
  Layout layout(p);
  os << "\nvoid bdl_program(void) {\n";
  if (p.hoistZeroSlice && !p.program.empty())
    os << "#if !defined(BDL_HOST_DEVICE) && BDL_FIXED_SLICE\n"
          "  BDL_WRITE(0, DMA_COOR_M, 0);\n#endif\n";
  for (size_t index = 1; index + 1 < end; ++index) {
    const Instruction &i = p.program[index];
    if (i.op == "rvm.config") {
      os << "  bdl_config();\n";
    } else if (i.op == "event.bind") {
      os << "  bdl_bind(" << i.id << ");\n";
    } else {
      // The complete-group check permits only input DMA at this point.
      // The original first guard is true at the initial m=n=0 coordinates.
      os << "  bdl_dma_" << StringRef(i.role).lower() << "(" << i.desc << ", "
         << i.id << ", " << layout.address(i, 0, 0) << ", 0, "
         << ((i.role == "A" || i.role == "B") ? i.panel : 0) << ");\n";
    }
  }
  os << "  bdl_program_body();\n}\n";
}

// Emit one HAL call per issue. The verifier checks the entire program,
// including the repetition grammar and resident input guards. In particular,
// this translation must not schedule a fresh GEMM from the shape.
LogicalResult translate(ModuleOp module, llvm::raw_ostream &os) {
  FailureOr<BDLPlan> plan = readProgram(module);
  if (failed(plan))
    return failure();
  const BDLPlan &p = *plan;
  auto define = [&](StringRef key, int64_t value) {
    os << "#define BDL_" << key << " " << value << "\n";
  };
  define("M", p.m);
  define("N", p.n);
  define("K", p.k);
  define("TM", p.tm);
  define("TN", p.tn);
  define("TK", p.tk);
  define("NK", p.nk);
  define("INIT", p.init);
  define("INPLACE", p.inplace);
  define("RELU", p.relu);
  if (p.eventConsumer == "rvv")
    define("RVV_EVENTS", 1);
  if (p.vectorAdd())
    define("PANEL_PIPELINE", 1);
  if (p.hoistZeroSlice)
    define("HOIST_ZERO_SLICE", 1);
  if (p.directCD)
    define("DIRECT_CD", 1);
  const size_t initialEnd = initialProducerGroupEnd(p);
  os << "#include \"bdl.h\"\n\n";
  if (initialEnd)
    os << "static __attribute__((noinline)) void bdl_program_body(void) {\n";
  else
    os << "void bdl_program(void) {\n";
  if (!initialEnd && p.hoistZeroSlice && !p.program.empty())
    os << "#if !defined(BDL_HOST_DEVICE) && BDL_FIXED_SLICE\n"
          "  BDL_WRITE(0, DMA_COOR_M, 0);\n#endif\n";
  if (!p.program.empty()) {
    TileLoop loop(p, os);
    loop.open();
    for (int64_t group = 0; group < p.accGroups; ++group) {
      loop.beginBody(group);
      bool repeat = false;
      for (size_t index = initialEnd; index < p.program.size(); ++index) {
        const Instruction &i = p.program[index];
        StringRef op = i.op;
        if (op == "tile.begin") {
          loop.begin(i.delta);
          continue;
        }
        if (op == "tile.end") {
          loop.end();
          continue;
        }
        if (op == "repeat.begin") {
          os.indent(loop.indent) << "for (uintptr_t pair = 0; pair < "
                                 << i.count << "; ++pair) {\n";
          repeat = true;
          continue;
        }
        if (op == "repeat.end") {
          os.indent(loop.indent) << "}\n";
          repeat = false;
          continue;
        }
        os.indent(loop.indent + (repeat || loop.guarded ? 2 : 0));
        if (op == "dma.load" || op == "dma.store") {
          if (i.first)
            os << "if (" << loop.coord(loop.inner) << " == 0) ";
          // The prologue seeds pinned A once. Subsequent stripe starts
          // reuse it, so only nonzero rows need a t+1 transfer.
          if (p.pinFirstA && i.role == "A" && loop.relative)
            os << "if (tile_m != 0) ";
          os << "bdl_dma_" << StringRef(i.role).lower() << "(" << i.desc << ", "
             << i.id << ", ";
          loop.address(i);
          os << ", ";
          if (p.reuseBRegisters && i.role == "A")
            os << loop.coord('m') << ", " << i.panel << " ^ (("
               << loop.coord('m') << " & 1) * 3)";
          else if (i.role == "A" || i.role == "B")
            os << loop.coord(i.role == "A" ? 'm' : 'n') << ", "
               << (repeat ? "2 * pair + " : "") << i.panel;
          else
            os << loop.coord('m') << ", " << loop.coord('n');
        } else if (op == "event.wait") {
          os << "bdl_wait(" << i.id << ", " << i.count;
          // Merged inputs after tile zero always omit exactly one arrival,
          // A at stripe starts and B elsewhere.
          if (i.first && p.pinFirstA)
            os << " - (m || n)";
          else if (i.first && p.overlap())
            // B is present on entry for the rest of the stripe.
            os << " - " << loop.layout.panelsPerGroup() << " * ("
               << loop.coord(loop.inner) << " != 0)";
          else if (i.first)
            os << " - (" << loop.coord(loop.inner) << " != 0)";
        } else if (op.consume_front("event.")) {
          os << "bdl_" << op << "(" << i.id;
        } else if (op == "rvm.config") {
          os << "bdl_config(";
        } else if (op == "rvm.arrive") {
          os << "bdl_m_arrive(" << i.id;
        } else if (op == "rvm.load" || op == "rvm.store") {
          if (p.reuseBRegisters && i.role == "B" && loop.relative)
            os << "if (" << loop.coord('m') << " == 0) ";
          if (i.first)
            os << "if (" << loop.coord(loop.inner) << " == 0) ";
          const bool xorK = loop.xorKLoad(i);
          if (op == "rvm.load") {
            os << "bdl_mload_" << StringRef(i.role).lower();
            if (xorK)
              os << "_k";
          } else {
            os << "bdl_mstore";
          }
          os << "(" << loop.reg(i) << ", ";
          if (xorK)
            loop.xorKAddress(i);
          else
            loop.address(i);
          os << ", " << i.stride;
        } else if (op == "rvm.mma" || op == "rvm.mul") {
          os << (op == "rvm.mul" ? "bdl_mul(" : "bdl_mma(") << loop.reg(i)
             << ", " << i.lhs << ", " << i.rhs;
        } else if (op == "rvv.add") {
          os << "bdl_v_add(";
          loop.vectorAddress("D", i.addr);
          os << ", " << i.lhs << ", ";
          loop.vectorAddress("C", i.rhs);
          os << ", " << i.count;
        } else if (op == "rvv.arrive") {
          os << "bdl_v_arrive(" << i.id;
        } else if (op == "rvv.relu") {
          os << "bdl_relu(";
          loop.address(i);
          os << ", " << i.count;
        } else if (op == "rvv.fence") {
          os << "bdl_fence(";
        } else {
          return module.emitError("unhandled BDL instruction ") << op;
        }
        os << ");\n";
      }
    }
    if (p.accGroups == 2)
      os << "      }\n";
    loop.close();
  }
  os << "}\n";
  if (initialEnd)
    emitInitialProducerGroup(p, initialEnd, os);
  return success();
}
} // namespace

namespace buddy {
void registerBDLToCTranslation() {
  TranslateFromMLIRRegistration registration(
      "bdl-to-c", "Translate a BDLv1-mini program to a C HAL issue stream",
      translate,
      [](DialectRegistry &registry) { registry.insert<BDLDialect>(); });
}
} // namespace buddy
