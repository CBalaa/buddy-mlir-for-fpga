//===- LowerARefToBDL.cpp - Map ARef GEMM tasks to BDLv1-mini -------------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "ARef/ARef.h"
#include "Analysis/ARefGemm.h"
#include "Analysis/ARefSchedule.h"
#include "BDL/BDLPlan.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"

using namespace mlir;

namespace buddy::bdl {
namespace {

Value root(Value value) {
  while (auto view = value.getDefiningOp<ViewLikeOpInterface>())
    value = view.getViewSource();
  return value;
}

// The periodic hardware template refines the accumulator chain, but has
// no instruction for an arbitrary barrier in the source graph. Check the
// entire program, including panels beyond the placement sample. The sole
// removable edge is a WAR dependency on *private* A/B scratch storage
// proven by analyzeGemm. BDL allocates fresh slots and checks their actual
// reader lifetimes independently.
LogicalResult checkDependencies(func::FuncOp fn, Block &block, Value chain,
                                DenseSet<Value> &written) {
  for (Operation &op : block) {
    auto reject = [&]() -> LogicalResult {
      return op.emitError("BDL GEMM cannot preserve this ARef dependency");
    };
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (loop.getInitArgs().front() != chain)
        return reject();
      if (failed(checkDependencies(fn, *loop.getBody(),
                                   loop.getRegionIterArg(0), written)))
        return failure();
      chain = loop.getResult(0);
    } else if (auto copy = dyn_cast<aref::CopyOp>(op)) {
      Value src = root(copy.getSource());
      if (src == fn.getArgument(0) || src == fn.getArgument(1)) {
        Value dst = root(copy.getTarget());
        bool shared =
            !written.insert(dst).second || dst.getParentBlock() != &block;
        unsigned writers = 0;
        for (Value dep : copy.getDeps()) {
          if (dep.getDefiningOp<aref::PutEnterOp>())
            ++writers;
          else if (!shared || dep != chain)
            return reject();
        }
        if (writers != 1)
          return reject();
      } else {
        if (llvm::any_of(copy.getDeps(),
                         [&](Value dep) { return dep != chain; }))
          return reject();
        chain = copy.getDone();
      }
    } else if (auto put = dyn_cast<aref::PutExitOp>(op)) {
      for (Value done : put.getDone()) {
        auto copy = done.getDefiningOp<aref::CopyOp>();
        if (!copy || !llvm::is_contained(copy.getDeps(), put.getLease()))
          return reject();
      }
    } else if (auto exec = dyn_cast<aref::ExecuteOp>(op)) {
      DenseSet<Value> allowed;
      allowed.insert(chain);
      for (Value dep : exec.getDeps())
        if (auto get = dep.getDefiningOp<aref::GetEnterOp>()) {
          allowed.insert(dep);
          allowed.insert(get.getReady());
        }
      if (llvm::any_of(exec.getDeps(),
                       [&](Value dep) { return !allowed.contains(dep); }))
        return reject();
      chain = exec.getDone();
    } else if (auto get = dyn_cast<aref::GetExitOp>(op)) {
      for (Value done : get.getDone()) {
        auto exec = done.getDefiningOp<aref::ExecuteOp>();
        if (!exec || !llvm::is_contained(exec.getDeps(), get.getLease()))
          return reject();
      }
    } else if (isa<aref::AwaitOp>(op)) {
      auto store = chain ? chain.getDefiningOp<aref::CopyOp>() : aref::CopyOp();
      if (!store || store.getTarget() != fn.getArguments().back())
        return reject();
    } else if (auto yield = dyn_cast<scf::YieldOp>(op)) {
      if (yield.getOperand(0) != chain)
        return reject();
    }
  }
  return success();
}

// Bind both sides of a v2 projection. This detects stale schedules, missing
// receipts and transplants of otherwise individually valid resource plans.
StringAttr receipt(ModuleOp module) {
  auto fn = cast<func::FuncOp>(module.getBody()->front());
  std::string text;
  llvm::raw_string_ostream os(text);
  if (auto schedule = fn->getAttr("aref.schedule"))
    os << schedule;
  os << '\n' << module->getAttr("bdl.plan");
  llvm::SHA256 hash;
  hash.update(text);
  return StringAttr::get(module.getContext(), llvm::toHex(hash.final(), true));
}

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
  DenseSet<Value> written;
  if (failed(checkDependencies(fn, fn.front(), {}, written)))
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
  auto stamp = module->getAttr("bdl.mapped_from");
  if ((!p->pipeline.empty() || stamp) && stamp != receipt(module))
    return module.emitError(
        "BDL mapping refers to a different ARef schedule or BDL plan");
  if (p->m != spec->m || p->n != spec->n || p->k != spec->k ||
      p->nk != spec->nk || p->init == spec->zero ||
      p->inplace != spec->inplace || p->relu != spec->relu)
    return module.emitError("BDL plan disagrees with ARef GEMM semantics");
  return p;
}

// Fold the ideal issue streams into a periodic E6 template. Use the
// majority preference for pair ordering, and the median position of
// postprocessing within a concurrent matrix task of the following tile.
// Legalization may restrict these preferences further on each candidate.
LogicalResult project(func::FuncOp fn, BDLPlan &p, bool defaultReuse) {
  aref::ScheduleSlice slice;
  if (failed(aref::firstSlice(fn, slice)))
    return failure();
  const auto &o = slice.options;
  bool intra = o.depth > 1 && (o.pipeline == "intra" || o.pipeline == "both");
  bool inter = o.window > 1 && (o.pipeline == "inter" || o.pipeline == "both");
  p.pipeline =
      inter ? (intra ? "both" : "inter") : (intra ? "intra" : "serial");
  p.order = o.order;
  if (defaultReuse)
    p.resident = o.reuse && inter;
  using Placement = aref::Placement;
  struct Tile {
    const Placement *seed = nullptr, *input = nullptr, *post = nullptr;
    SmallVector<const Placement *> dots;
  };
  std::map<int64_t, Tile> tiles;
  auto inner = o.order == "nm" ? llvm::divideCeil(p.m, o.tm)
                               : llvm::divideCeil(p.n, o.tn);
  int64_t pairs = 0, seeds = 0;
  const auto &where = slice.schedule.placements;
  for (auto [id, node] : llvm::enumerate(slice.graph.nodes)) {
    if (node.resource.empty())
      continue;
    if (node.m < 0 || node.n < 0)
      return fn.emitError(
          "BDL mapping requires a partitionable ARef GEMM graph");
    auto &tile = tiles[o.order == "nm" ? node.n * inner + node.m
                                       : node.m * inner + node.n];
    if (node.kind == "matmul") {
      const Placement &a = where[node.inputA], &b = where[node.inputB];
      pairs += b.sequence < a.sequence ? 1 : -1;
      tile.dots.push_back(&where[id]);
      if (node.panel == 0)
        tile.input = a.sequence < b.sequence ? &a : &b;
    } else if (node.kind == "load_c" || node.kind == "zero") {
      tile.seed = &where[id];
    } else if (node.kind == (p.relu ? "relu" : "store")) {
      tile.post = &where[id];
    }
  }
  SmallVector<double> fractions;
  const Placement *previous = nullptr;
  for (const auto &entry : tiles) {
    const auto &tile = entry.second;
    if (tile.input && tile.seed)
      seeds += tile.input->sequence < tile.seed->sequence ? 1 : -1;
    if (previous && !tile.dots.empty()) {
      // The ideal machine may interleave K chains. E6 reuses one Acc set,
      // so project the phase within the overlapping dot onto panel zero.
      // In a gap use the next dot, saturating at the end of the chain.
      auto overlap = llvm::find_if(tile.dots, [&](const Placement *dot) {
        return dot->end > previous->issue;
      });
      const auto *dot =
          overlap == tile.dots.end() ? tile.dots.back() : *overlap;
      double elapsed = previous->issue - dot->start;
      fractions.push_back(
          std::clamp(elapsed / (dot->end - dot->start), 0., 1.));
    }
    previous = tile.post;
  }
  p.bFirst = pairs > 0;
  p.inputsFirst = seeds > 0;
  if (!fractions.empty()) {
    llvm::sort(fractions);
    // These bounds are the target's maximum encodable shape. schedule()
    // clamps the resulting index again after register-pressure retiling.
    auto groups = [](int64_t n, int64_t unit, int64_t limit) {
      return std::clamp<int64_t>(n / unit, 1, limit / unit);
    };
    int64_t mmas = groups(p.tm, BDLTargetInfo::mmaM, 64) *
                   groups(p.tn, BDLTargetInfo::mmaN, 64) *
                   groups(p.tk, BDLTargetInfo::mmaK,
                          BDLTargetInfo::pageSize / BDLTargetInfo::mmaM);
    p.retireAt = std::max<int64_t>(1, fractions[fractions.size() / 2] * mmas);
  }
  return success();
}

template <bool strict>
struct PlanPass : PassWrapper<PlanPass<strict>, OperationPass<ModuleOp>> {
  using Base = PassWrapper<PlanPass<strict>, OperationPass<ModuleOp>>;
  template <class T> using Option = typename Base::template Option<T>;
  using Base::getOperation;
  using Base::signalPassFailure;
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PlanPass)
  PlanPass() = default;
  PlanPass(const PlanPass &other) : Base(other) {}

  StringRef getArgument() const final {
    return strict ? "bdl-map" : "bdl-plan";
  }
  StringRef getDescription() const final {
    return "Allocate BDLv1-mini resources and schedule the E6 issue stream";
  }
  Option<std::string> pipeline{
      *this, "pipeline",
      llvm::cl::desc("Physical pipeline (serial, intra, inter, both)")};
  Option<std::string> order{
      *this, "order", llvm::cl::init("nm"),
      llvm::cl::desc("Outer to inner output axes: nm or mn")};
  Option<std::string> eventConsumer{
      *this, "event-consumer", llvm::cl::init("rvm"),
      llvm::cl::desc("Event consumer: rvm or rvv")};
  Option<bool> deferDrain{
      *this, "defer-drain", llvm::cl::init(false),
      llvm::cl::desc("Consume the pending matrix drain on the next tile")};
  Option<int64_t> drainAt{
      *this, "drain-at", llvm::cl::init(1),
      llvm::cl::desc("Acknowledge E2(t-1) after this many MMAs")};
  Option<int64_t> prefetchAt{
      *this, "prefetch-at",
      llvm::cl::desc("Prefetch inputs for t+1 after this many MMAs")};
  Option<int64_t> writebackAt{
      *this, "writeback-at",
      llvm::cl::desc("Submit D(t-1) after this many MMAs")};
  Option<int64_t> writebackWaitAt{
      *this, "writeback-wait-at", llvm::cl::init(1),
      llvm::cl::desc("Acknowledge E3(t-2) after this many MMAs")};
  Option<int64_t> inputStages{
      *this, "input-stages", llvm::cl::init(2),
      llvm::cl::desc("Independent cross-tile A/B/C slots (2 or 3)")};
  Option<int64_t> accGroups{
      *this, "acc-groups", llvm::cl::init(1),
      llvm::cl::desc("Alternating output accumulator sets (1 or 2)")};
  Option<bool> interleaveCD{
      *this, "interleave-cd", llvm::cl::init(false),
      llvm::cl::desc("Alternate previous D stores with current C loads")};
  Option<std::string> inputEvents{
      *this, "input-events", llvm::cl::init("split"),
      llvm::cl::desc("Use split or merged input events")};
  Option<bool> pinFirstA{
      *this, "pin-first-a", llvm::cl::init(false),
      llvm::cl::desc("Keep the first A tile resident across all N stripes")};
  Option<bool> directCD{
      *this, "direct-cd", llvm::cl::init(false),
      llvm::cl::desc("Use row-major C and D DMA descriptors for full tiles")};
  Option<bool> lastUse{
      *this, "last-use", llvm::cl::init(false),
      llvm::cl::desc(
          "Reload each M operand immediately after its last reader")};
  Option<int64_t> accHandoff{
      *this, "acc-handoff", llvm::cl::init(0),
      llvm::cl::desc(
          "Start this many new MMAs before the previous E2 arrival")};
  Option<std::string> waitPlacement{
      *this, "wait-placement", llvm::cl::init("original"),
      llvm::cl::desc("Single-panel cross-tile waits: original, early-input, "
                     "late-write or edges")};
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
      llvm::cl::desc("Input slot bank policy (split, compact or colored)")};
  Option<bool> resident{
      *this, "resident", llvm::cl::init(false),
      llvm::cl::desc(
          "Keep invariant A or B panels between output tiles when they fit")};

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
    p.pipeline = pipeline.getValue();
    p.order = order.getValue();
    p.resident = resident.hasValue() ? resident.getValue()
                                     : p.inter() || fn->hasAttr("aref.reuse_b");
    if constexpr (strict) {
      if (pipeline.hasValue() || order.hasValue()) {
        module.emitError(
            "set pipeline and order on --aref-schedule before --bdl-map");
        return signalPassFailure();
      }
      if (failed(project(fn, p, !resident.hasValue())))
        return signalPassFailure();
    }
    if (p.pipeline.empty() && order.hasValue()) {
      module.emitError("order requires a pipeline");
      return signalPassFailure();
    }
    if (p.pipeline == "inter" && p.mode == "merge-ab-drain") {
      module.emitError("merged drain requires panel pipelining");
      return signalPassFailure();
    }
    // One physical schedule covers all K panels. Only overlap by default
    // when every structured loop has a verified two-stage ARef schedule.
    // Straight-line panels have no backedge and keep the target default.
    if (p.pipeline.empty() && !mode.hasValue() && !depth.hasValue()) {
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

    p.eventConsumer = eventConsumer.getValue();
    p.deferDrain = deferDrain;
    if (drainAt.hasValue() || prefetchAt.hasValue() || writebackAt.hasValue() ||
        writebackWaitAt.hasValue() || inputStages.hasValue() ||
        accGroups.hasValue() || interleaveCD.hasValue() ||
        inputEvents.hasValue() || pinFirstA.hasValue() || directCD.hasValue() ||
        lastUse.hasValue() || accHandoff.hasValue()) {
      if (drainAt <= 0) {
        module.emitError("drain-at must be positive");
        return signalPassFailure();
      }
      p.drainAt = drainAt;
      p.prefetchAt = prefetchAt.hasValue() ? prefetchAt.getValue() : p.drainAt;
      p.writebackAt =
          writebackAt.hasValue() ? writebackAt.getValue() : p.drainAt;
      p.writebackWaitAt = writebackWaitAt;
      p.inputStages = inputStages;
      p.accGroups = accGroups;
      p.interleaveCD = interleaveCD;
      p.inputEvents = inputEvents.getValue();
      p.pinFirstA = pinFirstA;
      p.directCD = directCD;
      p.lastUse = lastUse;
      p.accHandoff = accHandoff;
    }
    WaitPlacement placement = WaitPlacement::Original;
    if (waitPlacement == "early-input")
      placement = WaitPlacement::EarlyInput;
    else if (waitPlacement == "late-write")
      placement = WaitPlacement::LateWrite;
    else if (waitPlacement == "edges")
      placement = WaitPlacement::Edges;
    else if (waitPlacement != "original") {
      module.emitError("unknown wait placement");
      return signalPassFailure();
    }
    if (std::string error = schedule(p, !resident.hasValue(), placement);
        !error.empty()) {
      module.emitError("cannot plan BDL GEMM: ") << error;
      return signalPassFailure();
    }
    writePlan(module, p);
    if (!p.pipeline.empty())
      module->setAttr("bdl.mapped_from", receipt(module));
    else
      module->removeAttr("bdl.mapped_from");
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
  PassRegistration<PlanPass<false>>();
  PassRegistration<PlanPass<true>>();
  PassRegistration<ProgramPass<Action::VerifyPlan>>();
  PassRegistration<ProgramPass<Action::Print>>();
  PassRegistration<ProgramPass<Action::Emit>>();
  PassRegistration<ProgramPass<Action::VerifyProgram>>();
}
} // namespace buddy::bdl
