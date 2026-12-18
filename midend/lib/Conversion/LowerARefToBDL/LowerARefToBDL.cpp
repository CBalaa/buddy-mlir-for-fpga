//===- LowerARefToBDL.cpp - Map ARef GEMM tasks to BDLv1-mini -------------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "ARef/ARef.h"
#include "Analysis/ARefGemm.h"
#include "BDL/BDLPlan.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace buddy::bdl {
namespace {

// Always re-derive the GEMM from the actual ARef bodies. A plan attached
// before an edit to the source must not silently compile an older program.
FailureOr<aref::GemmSpec> source(ModuleOp module, StringRef mode) {
  if (!llvm::hasSingleElement(*module.getBody()) ||
      !isa<func::FuncOp>(module.getBody()->front()))
    return module.emitError("BDL expects exactly one ARef GEMM entry");
  auto fn = cast<func::FuncOp>(module.getBody()->front());
  if (failed(aref::verifyARef(fn)))
    return failure();
  bool execute = false, copy = false, channel = false, multiple = false;
  fn.walk([&](Operation *op) {
    execute |= isa<aref::ExecuteOp>(op);
    copy |= isa<aref::CopyOp>(op);
    if (auto create = dyn_cast<aref::CreateOp>(op)) {
      channel = true;
      multiple |= create.getReaders() != 1;
    }
  });
  auto spec = aref::analyzeGemm(fn);
  if (failed(spec))
    return failure();
  // Empty outputs have no tasks. K = 0 still copies (or fills) the seed
  // and writes the output, but has no input-panel channels.
  if (spec->m && spec->n && (!copy || (spec->k && (!execute || !channel))))
    return fn.emitError("BDL planning requires asynchronous GEMM channels");
  if (multiple && mode == "merge-ab-drain")
    return fn.emitError("merge-ab-drain requires a single RVM reader");
  return spec;
}

FailureOr<BDLPlan> checkedPlan(ModuleOp module) {
  auto p = readPlan(module);
  if (failed(p))
    return failure();
  auto spec = source(module, p->mode);
  if (failed(spec))
    return failure();
  if (p->m != spec->m || p->n != spec->n || p->k != spec->k ||
      p->nk != spec->nk || p->init == spec->zero ||
      p->inplace != spec->inplace || p->relu != spec->relu)
    return module.emitError("BDL plan disagrees with ARef GEMM semantics");
  return p;
}

struct PlanPass : PassWrapper<PlanPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PlanPass)
  PlanPass() = default;
  PlanPass(const PlanPass &other) : PassWrapper(other) {}

  StringRef getArgument() const final { return "bdl-plan"; }
  StringRef getDescription() const final {
    return "Allocate BDLv1-mini resources and schedule the E6 issue stream";
  }
  Option<std::string> mode{
      *this, "mode", llvm::cl::init(BDLTargetInfo::mode),
      llvm::cl::desc("serial, double-buffer or merge-ab-drain (default follows "
                     "the verified ARef loop schedule)")};
  Option<int64_t> tm{*this, "tile-m", llvm::cl::init(BDLTargetInfo::tileM),
                     llvm::cl::desc("Requested output tile rows")};
  Option<int64_t> tn{*this, "tile-n", llvm::cl::init(BDLTargetInfo::tileN),
                     llvm::cl::desc("Requested output tile columns")};
  Option<int64_t> tk{*this, "tile-k", llvm::cl::init(BDLTargetInfo::tileK),
                     llvm::cl::desc("Requested reduction panel width")};
  Option<int64_t> depth{
      *this, "depth", llvm::cl::init(BDLTargetInfo::depth),
      llvm::cl::desc("Number of input slots (1 forces serial, or 2)")};
  Option<int64_t> groups{
      *this, "groups", llvm::cl::init(BDLTargetInfo::groups),
      llvm::cl::desc("Requested live M register groups (1 or 2)")};
  Option<std::string> banks{
      *this, "banks", llvm::cl::init(BDLTargetInfo::banks),
      llvm::cl::desc("Input slot bank policy (split or compact)")};
  Option<bool> resident{
      *this, "resident", llvm::cl::init(false),
      llvm::cl::desc("Keep invariant B panels between M tiles when they fit")};

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto spec = source(module, mode.getValue());
    if (failed(spec))
      return signalPassFailure();
    BDLPlan p;
    p.m = spec->m;
    p.n = spec->n;
    p.k = spec->k;
    p.nk = spec->nk;
    p.init = !spec->zero;
    p.inplace = spec->inplace;
    p.relu = spec->relu;
    p.mode = mode.getValue();
    p.tm = tm;
    p.tn = tn;
    p.tk = tk;
    p.groups = groups;
    p.depth = depth;
    p.banks = banks.getValue();
    auto fn = cast<func::FuncOp>(module.getBody()->front());
    // One physical schedule covers all K panels. Only overlap by default
    // when every structured loop has a verified two-stage ARef schedule.
    // Straight-line panels have no backedge and keep the target default.
    if (!mode.hasValue() && !depth.hasValue()) {
      auto loops = fn.getOps<scf::ForOp>();
      if (!loops.empty() && (!fn->hasAttr("aref.prefetch") ||
                             llvm::any_of(loops, [](scf::ForOp loop) {
                               return !loop->hasAttr("aref.stages");
                             })))
        p.mode = "serial";
    }
    // The device ABI snapshots all inputs into separate packed buffers
    // before issuing any DMA. Reuse therefore does not depend on alias
    // annotations on the caller's original A/B/C/D pointers.
    p.resident =
        resident.hasValue() ? resident.getValue() : fn->hasAttr("aref.reuse_b");
    if (std::string error = schedule(p, !resident.hasValue()); !error.empty()) {
      module.emitError("cannot plan BDL GEMM: ") << error;
      return signalPassFailure();
    }
    writePlan(module, p);
  }
};

enum class Action { VerifyPlan, Print, Emit, VerifyProgram };

template <Action action>
struct ProgramPass : PassWrapper<ProgramPass<action>, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ProgramPass)
  StringRef getArgument() const final {
    switch (action) {
    case Action::VerifyPlan:
      return "bdl-plan-verify";
    case Action::Print:
      return "bdl-print-plan";
    case Action::Emit:
      return "bdl-emit";
    case Action::VerifyProgram:
      return "bdl-verify";
    }
    llvm_unreachable("unknown BDL pass");
  }
  StringRef getDescription() const final {
    switch (action) {
    case Action::VerifyPlan:
      return "Check the schedule against the ARef kernel";
    case Action::Print:
      return "Print the verified BDL plan as JSON on stderr";
    case Action::Emit:
      return "Materialize BDL operations in E6 issue order";
    case Action::VerifyProgram:
      return "Verify BDL resource and completion constraints";
    }
    llvm_unreachable("unknown BDL pass");
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<BDLDialect>();
  }
  void runOnOperation() override {
    ModuleOp module = this->getOperation();
    bool low = action == Action::VerifyProgram ||
               (action == Action::Print && !module->hasAttr("bdl.plan"));
    auto p = low ? readProgram(module) : checkedPlan(module);
    if (failed(p))
      return this->signalPassFailure();
    if constexpr (action == Action::Print)
      printPlan(*p, llvm::errs());
    if constexpr (action == Action::Emit)
      emitProgram(module, *p);
  }
};
} // namespace

void registerBDLPasses() {
  PassRegistration<PlanPass>();
  PassRegistration<ProgramPass<Action::VerifyPlan>>();
  PassRegistration<ProgramPass<Action::Print>>();
  PassRegistration<ProgramPass<Action::Emit>>();
  PassRegistration<ProgramPass<Action::VerifyProgram>>();
}
} // namespace buddy::bdl
