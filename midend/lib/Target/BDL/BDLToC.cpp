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

  TileLoop(const BDLPlan &p, llvm::raw_ostream &os)
      : layout(p), outer(p.order[0]), inner(p.order[1]), os(os) {}

  void open() {
    auto loop = [&](char idx, int64_t count) {
      os << "for (uintptr_t " << idx << " = 0; " << idx << " < " << count
         << "; ++" << idx << ") {\n";
    };
    os.indent(2);
    loop(outer, layout.outerTiles());
    os.indent(4);
    loop(inner, layout.innerTiles());
    if (layout.p.inter())
      os << "      const uintptr_t parity = (" << outer << " * "
         << layout.innerTiles() << " + " << inner << ") & 1;\n";
  }

  void begin(int64_t delta) {
    guarded = true;
    relative = delta == 1 || delta == -1;
    auto last = layout.innerTiles() - 1;
    os << "      if (";
    if (delta == 0)
      os << "!m && !n";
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
    os << "        const uintptr_t wrap = " << inner
       << " == " << (next ? last : 0) << ";\n"
       << "        const uintptr_t tile_" << inner << " = wrap ? "
       << (next ? 0 : last) << " : " << inner << (next ? " + 1" : " - 1")
       << ";\n"
       << "        const uintptr_t tile_" << outer << " = " << outer
       << (next ? " + wrap" : " - wrap")
       << ";\n"
       // A guarded wait on its own does not use either coordinate.
       << "        (void)tile_m; (void)tile_n;\n";
  }

  void end() {
    guarded = relative = false;
    os << "      }\n";
  }

  StringRef coord(char axis) const {
    if (axis == 'm')
      return relative ? "tile_m" : "m";
    return relative ? "tile_n" : "n";
  }

  void address(const Instruction &i) {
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
  os << "#include \"bdl.h\"\n\nvoid bdl_program(void) {\n";
  if (!p.program.empty()) {
    TileLoop loop(p, os);
    loop.open();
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
        os << "      for (uintptr_t pair = 0; pair < " << i.count
           << "; ++pair) {\n";
        repeat = true;
        continue;
      }
      if (op == "repeat.end") {
        os << "      }\n";
        repeat = false;
        continue;
      }
      os.indent(repeat || loop.guarded ? 8 : 6);
      if (op == "dma.load" || op == "dma.store") {
        if (i.first)
          os << "if (" << loop.coord(loop.inner) << " == 0) ";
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
        if (i.first)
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
        os << "(" << i.reg << ", ";
        loop.address(i);
        os << ", " << i.stride;
      } else if (op == "rvm.mma") {
        os << "bdl_mma(" << i.reg << ", " << i.lhs << ", " << i.rhs;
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
    os << "    }\n  }\n";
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
