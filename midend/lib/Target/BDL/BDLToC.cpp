//===- BDLToC.cpp - Translate a verified BDL issue stream to C ----------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "BDL/BDL.h"
#include "mlir/Tools/mlir-translate/Translation.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace buddy::bdl;

namespace {
// Emit one HAL call per issue. The verifier checks the entire program,
// including the repetition grammar and the first-M-tile guards. In particular,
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
  os << "#include \"bdl.h\"\n\nvoid bdl_program(void) {\n";
  if (!p.program.empty()) {
    os << "  for (uintptr_t n = 0; n < " << llvm::divideCeil(p.n, p.tn)
       << "; ++n) {\n"
       << "    for (uintptr_t m = 0; m < " << llvm::divideCeil(p.m, p.tm)
       << "; ++m) {\n";
    bool repeat = false;
    for (const Instruction &i : p.program) {
      StringRef op = i.op;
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
      os.indent(repeat ? 8 : 6);
      if (op == "dma.load" || op == "dma.store") {
        if (i.first)
          os << "if (m == 0) ";
        os << "bdl_dma_" << StringRef(i.role).lower() << "(" << i.desc << ", "
           << i.id << ", " << i.addr << ", ";
        if (i.role == "A" || i.role == "B")
          os << (i.role == "A" ? "m" : "n") << ", "
             << (repeat ? "2 * pair + " : "") << i.panel;
        else
          os << "m, n";
      } else if (op == "event.wait") {
        os << "bdl_wait(" << i.id << ", " << i.count;
        if (i.first)
          os << " - (m != 0)";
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
        os << "(" << i.reg << ", " << i.addr << ", " << i.stride;
      } else if (op == "rvm.mma") {
        os << "bdl_mma(" << i.reg << ", " << i.lhs << ", " << i.rhs;
      } else if (op == "rvv.relu") {
        os << "bdl_relu(" << i.addr << ", " << i.count;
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
