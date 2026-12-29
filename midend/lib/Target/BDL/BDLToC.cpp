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
  int64_t parity = 0;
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
    os.indent(4);
    loop(inner, layout.innerTiles());
    if (layout.p.inputStages == 3)
      os << "      const uintptr_t next_stage = stage == 2 ? 0 : stage + 1;\n";
    inputBases(false);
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
    os.indent(indent) << "}\n";
  }

  StringRef coord(char axis) const {
    if (axis == 'm')
      return relative ? "tile_m" : "m";
    return relative ? "tile_n" : "n";
  }

  void address(const Instruction &i) {
    // In the three-stage template, input transfers in relative scopes
    // always target t+1. Current colored loads share the per-tile or
    // per-stripe base, keeping the in-tile offset a constant.
    if (layout.p.inputStages == 3 &&
        (i.role == "A" || i.role == "B" || i.role == "C")) {
      StringRef stage = relative ? "next_stage" : "stage";
      if (stationary(i.role[0]))
        stage = relative ? "(wrap ? next_stripe : stripe)" : "stripe";
      if (layout.p.banks == "colored") {
        char role = i.role[0];
        if (relative)
          selectBase(role, stage);
        else
          os << "base" << role;
        int64_t offset = i.addr - base(role, 0);
        if (offset || i.op == "rvm.load")
          os << " + " << offset;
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
  if (p.overlap())
    define("PANEL_PIPELINE", 1);
  if (p.directCD)
    define("DIRECT_CD", 1);
  os << "#include \"bdl.h\"\n\nvoid bdl_program(void) {\n";
  if (!p.program.empty()) {
    TileLoop loop(p, os);
    loop.open();
    for (int64_t group = 0; group < p.accGroups; ++group) {
      loop.beginBody(group);
      bool repeat = false;
      for (const Instruction &i : p.program) {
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
          if (i.role == "A" || i.role == "B")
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
            // Each K512 group loads both B subtiles at the stripe head.
            os << " - 2 * (" << loop.coord(loop.inner) << " != 0)";
          else if (i.first)
            os << " - (" << loop.coord(loop.inner) << " != 0)";
        } else if (op.consume_front("event.")) {
          os << "bdl_" << op << "(" << i.id;
        } else if (op == "rvm.config") {
          os << "bdl_config(";
        } else if (op == "rvm.arrive") {
          os << "bdl_m_arrive(" << i.id;
        } else if (op == "rvm.load" || op == "rvm.store") {
          if (op == "rvm.load")
            os << "bdl_mload_" << StringRef(i.role).lower();
          else
            os << "bdl_mstore";
          os << "(" << loop.reg(i) << ", ";
          loop.address(i);
          os << ", " << i.stride;
        } else if (op == "rvm.mma" || op == "rvm.mul") {
          os << (op == "rvm.mul" ? "bdl_mul(" : "bdl_mma(") << loop.reg(i)
             << ", " << i.lhs << ", " << i.rhs;
        } else if (op == "rvv.add") {
          os << "bdl_v_add(" << i.addr << ", " << i.lhs << ", " << i.rhs << ", "
             << i.count;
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
