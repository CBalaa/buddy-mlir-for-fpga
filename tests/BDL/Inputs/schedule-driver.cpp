//===- schedule-driver.cpp - Low-level BDL scheduler tests ----------------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "BDL/BDLPlan.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

namespace {
llvm::cl::opt<std::string> input(llvm::cl::Positional, llvm::cl::Required,
                                 llvm::cl::desc("low-level BDL input"));
llvm::cl::opt<int64_t> m("m", llvm::cl::init(0));
llvm::cl::opt<int64_t> n("n", llvm::cl::init(0));
llvm::cl::opt<int64_t> k("k", llvm::cl::init(0));
llvm::cl::opt<int64_t> tk("tk", llvm::cl::init(0));
llvm::cl::opt<bool> automatic("automatic", llvm::cl::init(false));
llvm::cl::opt<bool> autoResident("auto-resident", llvm::cl::init(true));
llvm::cl::opt<bool> defaultPoints("default-points", llvm::cl::init(false));
llvm::cl::opt<bool> expectRejected("expect-rejected", llvm::cl::init(false));
llvm::cl::opt<std::string> gemmSchedule("gemm-schedule");
llvm::cl::opt<std::string> eventConsumer("event-consumer");
llvm::cl::opt<int64_t> drainAt("drain-at", llvm::cl::init(-1));
} // namespace

int main(int argc, char **argv) {
  llvm::cl::ParseCommandLineOptions(argc, argv);
  mlir::MLIRContext context;
  context.getOrLoadDialect<buddy::bdl::BDLDialect>();
  auto module = mlir::parseSourceFile<mlir::ModuleOp>(input, &context);
  if (!module)
    return 1;
  auto plan = buddy::bdl::readProgram(*module);
  if (mlir::failed(plan))
    return 1;
  if (m)
    plan->m = m;
  if (n)
    plan->n = n;
  if (k)
    plan->k = k;
  if (tk)
    plan->tk = tk;
  if (defaultPoints) {
    const int64_t accs = (plan->tm / buddy::bdl::BDLTargetInfo::mmaM) *
                         (plan->tn / buddy::bdl::BDLTargetInfo::mmaN);
    const int64_t steps = plan->tk / buddy::bdl::BDLTargetInfo::mmaK;
    plan->drainAt = std::min(3 * accs, accs * (steps - 1));
    plan->writebackAt = plan->drainAt;
  }
  if (!gemmSchedule.empty())
    plan->gemmSchedule = gemmSchedule;
  if (!eventConsumer.empty())
    plan->eventConsumer = eventConsumer;
  if (drainAt >= 0)
    plan->drainAt = drainAt;
  // This entry never invokes ARef passes or its protocol model. The
  // scheduler's own independent resource and event verifier still runs.
  if (automatic) {
    std::string before, after;
    llvm::raw_string_ostream beforeStream(before), afterStream(after);
    buddy::bdl::printPlan(*plan, beforeStream);
    bool selected =
        buddy::bdl::selectAutomaticGemmSchedule(*plan, autoResident);
    buddy::bdl::printPlan(*plan, afterStream);
    if (expectRejected) {
      if (selected || before != after) {
        llvm::errs() << "rejected automatic candidate changed the plan\n";
        return 1;
      }
      llvm::outs() << "rejected candidate preserved exactly\n";
      return 0;
    }
    if (!selected) {
      llvm::errs() << "automatic candidate rejected\n";
      return 1;
    }
  } else {
    if (expectRejected) {
      llvm::errs() << "--expect-rejected requires --automatic\n";
      return 1;
    }
    std::string error = buddy::bdl::schedule(*plan, autoResident);
    if (!error.empty()) {
      llvm::errs() << error << '\n';
      return 1;
    }
  }
  buddy::bdl::emitProgram(*module, *plan);
  module->print(llvm::outs());
  return 0;
}
