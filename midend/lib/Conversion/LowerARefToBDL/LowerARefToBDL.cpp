//===- LowerARefToBDL.cpp - Map Triton-style ARef GEMM to BDLv1-mini ------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "ARef/ARef.h"
#include "Analysis/ARefGemm.h"
#include "Analysis/ARefSimulator.h"
#include "BDL/BDLPlan.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"
#include <set>

using namespace mlir;

namespace buddy::bdl {
namespace {

Value peelRoot(Value value) {
  while (true) {
    if (auto view = value.getDefiningOp<ViewLikeOpInterface>())
      value = view.getViewSource();
    else if (auto tr = value.getDefiningOp<memref::TransposeOp>())
      value = tr.getIn();
    else
      break;
  }
  return value;
}

// The periodic BDL hardware template preserves panel double-buffering,
// accumulator reduction chains, ReLU postprocessing, and rolling tile-drain
// writebacks, but cannot encode arbitrary ad-hoc stream barriers, synchronous
// `#aref.async_op<none>` fences, or local `memref.alloca` staging detours.
LogicalResult checkPreservableDependencies(func::FuncOp fn) {
  auto programs = fn.getOps<aref::ProgramOp>();
  if (programs.empty())
    return success();
  aref::ProgramOp prog = *programs.begin();

  auto checkAsyncOps = [](Operation *op, ArrayAttr attrs) -> bool {
    for (aref::AsyncOpKind kind : aref::parseAsyncOpArrayAttr(attrs))
      if (kind == aref::AsyncOpKind::None)
        return false;
    return true;
  };

  WalkResult walk = prog.walk([&](Operation *op) -> WalkResult {
    auto reject = [&]() {
      op->emitError("BDL GEMM cannot preserve this ARef dependency");
      return WalkResult::interrupt();
    };
    if (op->getParentOfType<aref::WithOp>() && isa<memref::AllocaOp>(op))
      return reject();
    if (auto putExit = dyn_cast<aref::PutExitOp>(op)) {
      if (!checkAsyncOps(op, putExit.getAsyncOps()))
        return reject();
    } else if (auto getExit = dyn_cast<aref::GetExitOp>(op)) {
      if (!checkAsyncOps(op, getExit.getAsyncOps()))
        return reject();
    } else if (auto create = dyn_cast<aref::CreateOp>(op)) {
      // Every channel in a BDL GEMM must feed a real GEMM payload
      // (`memref.copy` or `linalg.*`), not act as a dummy barrier-only
      // synchronization token.
      bool hasGemmPayload = false;
      for (Operation *u : create.getRef().getUsers()) {
        SmallVector<Value> bufs;
        if (auto pe = dyn_cast<aref::PutEnterOp>(u))
          llvm::append_range(bufs, pe.getBuffers());
        else if (auto ge = dyn_cast<aref::GetEnterOp>(u))
          llvm::append_range(bufs, ge.getBuffers());
        else if (auto bo = dyn_cast<aref::BufferOp>(u))
          llvm::append_range(bufs, bo.getBuffers());
        SmallVector<Value> worklist(bufs.begin(), bufs.end());
        while (!worklist.empty()) {
          Value cur = worklist.pop_back_val();
          for (Operation *bu : cur.getUsers()) {
            if (isa<ViewLikeOpInterface>(bu))
              worklist.push_back(bu->getResult(0));
            else if (auto cp = dyn_cast<memref::CopyOp>(bu)) {
              Value s = peelRoot(cp.getSource());
              Value d = peelRoot(cp.getTarget());
              if (isa<BlockArgument>(s) || isa<BlockArgument>(d) ||
                  cp->getParentOfType<aref::WithOp>().getEngine() == "rvm")
                hasGemmPayload = true;
            } else if (isa<linalg::LinalgOp>(bu)) {
              hasGemmPayload = true;
            }
          }
        }
      }
      if (!hasGemmPayload)
        return reject();
    }
    return WalkResult::advance();
  });
  return failure(walk.wasInterrupted());
}

// The physical GEMM template implements the generated rolling output window.
// Additional waits must not silently disappear when rebuilding that template.
LogicalResult checkStoreWaits(func::FuncOp fn, const aref::GemmSpec &spec,
                              const aref::SimulationResult &sim) {
  auto prog = *fn.getOps<aref::ProgramOp>().begin();
  auto policy = prog->getAttrOfType<StringAttr>("aref.pipeline");
  auto windowAttr = prog->getAttrOfType<IntegerAttr>("aref.window");
  int64_t window =
      policy && (policy == "inter" || policy == "both") && windowAttr
          ? windowAttr.getInt()
          : 1;
  bool structured = false;
  prog.walk([&](scf::ForOp) { structured = true; });
  bool hasWait = false;
  WalkResult checked = prog.walk([&](aref::WaitStoreOp wait) {
    hasWait = true;
    auto stream = wait->getParentOfType<aref::WithOp>();
    auto resource = sim.machine.resolveEngine(stream.getEngine().str());
    int64_t channelWindow = structured ? window : 1;
    if (wait.getWindow() != static_cast<uint64_t>(channelWindow) ||
        stream.getEngine() == "storer" ||
        (resource != "copy" && resource != "matrix")) {
      wait.emitOpError("BDL GEMM cannot preserve this ARef store wait");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (checked.wasInterrupted())
    return failure();
  if (!hasWait)
    return success();

  auto tm = prog->getAttrOfType<IntegerAttr>("aref.tile_m");
  auto tn = prog->getAttrOfType<IntegerAttr>("aref.tile_n");
  if (!tm || !tn || tm.getInt() <= 0 || tn.getInt() <= 0 || window <= 0)
    return fn.emitError("BDL GEMM cannot preserve this ARef store wait");
  int64_t mt = llvm::divideCeil(spec.m, tm.getInt());
  int64_t nt = llvm::divideCeil(spec.n, tn.getInt());
  bool nm = !prog->hasAttrOfType<StringAttr>("aref.order") ||
            prog->getAttrOfType<StringAttr>("aref.order") == "nm";
  // The structured generator emits full quadrants and fringes in separate
  // nests. Recover their actual output traversal instead of assuming n*Mt+m.
  using Coord = std::pair<int64_t, int64_t>;
  using Segment = std::pair<int64_t, int64_t>;
  auto segments = [&](int64_t size, int64_t tile) {
    SmallVector<Segment, 2> result;
    if (!structured) {
      result.emplace_back(0, llvm::divideCeil(size, tile));
    } else {
      if (size / tile)
        result.emplace_back(0, size / tile);
      if (size % tile)
        result.emplace_back(size / tile, 1);
    }
    return result;
  };
  auto ms = segments(spec.m, tm.getInt());
  auto ns = segments(spec.n, tn.getInt());
  const auto &outer = nm ? ns : ms;
  const auto &inner = nm ? ms : ns;
  std::map<Coord, int64_t> rank;
  for (auto [ob, oc] : outer)
    for (auto [ib, ic] : inner)
      for (int64_t o = ob; o < ob + oc; ++o)
        for (int64_t i = ib; i < ib + ic; ++i)
          rank[nm ? Coord{i, o} : Coord{o, i}] = rank.size();
  if (rank.size() != static_cast<size_t>(mt * nt))
    return fn.emitError("BDL GEMM cannot preserve this ARef store wait");

  const auto &nodes = sim.traceGraph.nodes;
  const auto &places = sim.schedule.placements;
  std::map<std::pair<std::string, int64_t>, int64_t> publishedTiles;
  for (const auto &node : nodes) {
    auto pos = rank.find({node.m, node.n});
    if (node.kind == "publish" && pos != rank.end())
      publishedTiles[{node.buffer, node.generation}] = pos->second;
  }
  auto observable = [&](const aref::Node &node) {
    // C -> ACC seeding is zero-cost in ARef and has no hardware task, including
    // K=0. Its accumulator reservation still marks the beginning of the tile.
    return !node.resource.empty() ||
           (node.kind == "reserve" &&
            sim.machine.resolveEngine(node.engine) == "matrix");
  };
  std::vector<std::set<int64_t>> taskTiles(nodes.size());
  for (auto [id, node] : llvm::enumerate(nodes)) {
    if (!observable(node))
      continue;
    if (node.kind == "reserve") {
      auto tile = publishedTiles.find({node.buffer, node.generation});
      if (tile != publishedTiles.end())
        taskTiles[id].insert(tile->second);
      continue;
    }
    auto pos = rank.find({node.m, node.n});
    if (pos == rank.end())
      continue;
    // Structured input copies have only one trustworthy coordinate. Their
    // matrix consumers identify all the output tiles using those copies.
    if (node.kind != "load_a" && node.kind != "load_b")
      taskTiles[id].insert(pos->second);
    if (node.kind == "matmul") {
      for (int64_t input : {node.inputA, node.inputB})
        if (input >= 0)
          taskTiles[input].insert(pos->second);
    }
  }

  auto streamKey = [&](size_t id) {
    return std::make_pair(nodes[id].engine, places[id].issuer);
  };
  using StreamKey = std::pair<std::string, int64_t>;
  using TileKey = std::tuple<std::string, int64_t, int64_t>;
  std::map<StreamKey, SmallVector<size_t>> operationsByStream;
  std::map<TileKey, int64_t> firstPrivatePC;
  for (auto [id, node] : llvm::enumerate(nodes)) {
    if (!observable(node))
      continue;
    auto key = streamKey(id);
    operationsByStream[key].push_back(id);
    if (taskTiles[id].size() == 1) {
      TileKey tileKey{key.first, key.second, *taskTiles[id].begin()};
      auto [pos, added] = firstPrivatePC.try_emplace(tileKey, node.pc);
      if (!added)
        pos->second = std::min(pos->second, node.pc);
    }
  }
  for (auto &[key, tasks] : operationsByStream)
    llvm::sort(tasks,
               [&](size_t a, size_t b) { return nodes[a].pc < nodes[b].pc; });

  std::map<std::pair<std::string, int64_t>, size_t> outputStores;
  for (auto [id, node] : llvm::enumerate(nodes))
    if (node.kind == "store")
      outputStores[{node.buffer, node.generation}] = id;

  std::set<TileKey> observed;
  for (size_t id = 0; id < nodes.size(); ++id) {
    const auto &wait = nodes[id];
    if (wait.kind != "wait_store")
      continue;
    // A delayed observer can depend on a newer completion of the same slot.
    // The monotonic completion counter still proves the requested generation
    // is complete. Recover its exact store from the channel-slot identity.
    auto reject = [&]() {
      return fn.emitError(
          "BDL GEMM cannot preserve this ARef store wait dependency");
    };
    bool completed = llvm::any_of(wait.deps, [&](int64_t dep) {
      if (dep < 0 || dep >= static_cast<int64_t>(nodes.size()))
        return false;
      const auto &node = nodes[dep];
      return (node.kind == "release" || node.kind == "store") &&
             node.buffer == wait.buffer && node.generation >= wait.generation;
    });
    auto target = outputStores.find({wait.buffer, wait.generation});
    if (!completed || target == outputStores.end())
      return reject();
    const auto &store = nodes[target->second];
    auto previous = rank.find({store.m, store.n});
    if (previous == rank.end())
      return reject();
    int64_t current = previous->second + window;
    if (current >= static_cast<int64_t>(rank.size()))
      return reject();
    auto key = streamKey(id);
    if (!observed.emplace(key.first, key.second, current).second)
      return reject();

    // A standard window wait precedes the first private task of the next
    // tile on this stream. Shared input copies may already serve other tiles.
    auto first = firstPrivatePC.find({key.first, key.second, current});
    if (first != firstPrivatePC.end() && first->second < wait.pc)
      return reject();
    const auto &tasks = operationsByStream[key];
    auto next = llvm::upper_bound(tasks, wait.pc, [&](int64_t pc, size_t task) {
      return pc < nodes[task].pc;
    });
    if (next == tasks.end() || !taskTiles[*next].count(current))
      return reject();
  }
  return success();
}

// Cryptographic receipt binding the ENTIRE ARef program (including its embedded
// abstract machine and all stream instructions) to the BDL physical plan.
StringAttr receipt(ModuleOp module) {
  auto fn = cast<func::FuncOp>(module.getBody()->front());
  std::string text;
  llvm::raw_string_ostream os(text);
  for (auto prog : fn.getOps<aref::ProgramOp>())
    os << prog << '\n';
  os << module->getAttr("bdl.plan");
  llvm::SHA256 hash;
  hash.update(text);
  return StringAttr::get(module.getContext(), llvm::toHex(hash.final(), true));
}

bool hasMultiUseInputBorrow(func::FuncOp fn) {
  bool multiUse = false;
  fn.walk([&](aref::GetEnterOp get) {
    bool isInputI8 =
        llvm::any_of(get.getRef().getType().getSlotTypes(), [](MemRefType ty) {
          return ty.getElementType().isSignlessInteger(8);
        });
    if (!isInputI8)
      return;
    SmallVector<Value> views(get.getBuffers().begin(), get.getBuffers().end());
    for (Operation *tokUser : get.getToken().getUsers()) {
      if (auto bufOp = dyn_cast<aref::BufferOp>(tokUser))
        llvm::append_range(views, bufOp.getBuffers());
    }
    DenseSet<Operation *> matmulUsers;
    while (!views.empty()) {
      Value v = views.pop_back_val();
      for (Operation *u : v.getUsers()) {
        if (isa<ViewLikeOpInterface>(u))
          views.push_back(u->getResult(0));
        else if (isa<linalg::MatmulOp>(u))
          matmulUsers.insert(u);
      }
    }
    if (matmulUsers.size() > 1)
      multiUse = true;
  });
  return multiUse;
}

FailureOr<aref::GemmSpec> source(ModuleOp module, StringRef mode,
                                 aref::SimulationResult *simOut = nullptr) {
  if (!llvm::hasSingleElement(*module.getBody()) ||
      !isa<func::FuncOp>(module.getBody()->front()))
    return module.emitError("BDL expects exactly one ARef GEMM entry");
  auto fn = cast<func::FuncOp>(module.getBody()->front());
  if (failed(aref::verifyARef(fn)))
    return failure();
  auto spec = aref::analyzeARefProgramGemm(fn);
  if (failed(spec))
    return failure();
  if (failed(checkPreservableDependencies(fn)))
    return failure();

  bool hasStoreWait = false;
  fn.walk([&](aref::WaitStoreOp) { hasStoreWait = true; });
  aref::SimulationResult localSim;
  if (simOut || hasStoreWait) {
    auto &sim = simOut ? *simOut : localSim;
    if (failed(aref::simulateARefProgram(fn, sim)) ||
        failed(checkStoreWaits(fn, *spec, sim)))
      return failure();
  }

  bool hasExec = false, hasCopy = false, hasChannel = false;
  bool multiReader = hasMultiUseInputBorrow(fn);
  fn.walk([&](Operation *op) {
    if (op->getParentOfType<aref::WithOp>()) {
      hasExec |= isa<linalg::LinalgOp>(op);
      hasCopy |= isa<memref::CopyOp>(op);
    }
    if (auto create = dyn_cast<aref::CreateOp>(op)) {
      hasChannel = true;
      DenseSet<Operation *> consumerStreams;
      for (Operation *u : create.getRef().getUsers()) {
        if (isa<aref::GetEnterOp, aref::GetExitOp>(u))
          if (auto w = u->getParentOfType<aref::WithOp>())
            consumerStreams.insert(w.getOperation());
      }
      if (consumerStreams.size() > 1)
        multiReader = true;
    }
  });
  if (simOut) {
    for (const aref::Node &n : simOut->traceGraph.nodes) {
      if (n.kind == "reserve" && n.readers != 1)
        multiReader = true;
    }
  }

  if (spec->m && spec->n &&
      (!hasCopy || (spec->k && (!hasExec || !hasChannel))))
    return fn.emitError("BDL planning requires asynchronous GEMM channels");

  if (multiReader && mode == "merge-ab-drain") {
    auto progs = fn.getOps<aref::ProgramOp>();
    bool fromReuse =
        !progs.empty() &&
        (*progs.begin())->getAttrOfType<BoolAttr>("aref.reuse") &&
        (*progs.begin())->getAttrOfType<BoolAttr>("aref.reuse").getValue();
    if (!fromReuse)
      return fn.emitError("merge-ab-drain requires a single RVM reader");
  }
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

// Project full-program multi-issuer simulation statistics into the periodic E6
// physical template.
LogicalResult project(func::FuncOp fn, const aref::SimulationResult &sim,
                      BDLPlan &p, bool defaultReuse) {
  auto programs = fn.getOps<aref::ProgramOp>();
  std::string reqPipeline = "both";
  std::string reqOrder = "nm";
  int64_t logicalTm = 32, logicalTn = 32, logicalDepth = 2, logicalWindow = 4;
  bool logicalReuse = false;

  if (programs.empty() ||
      !(*programs.begin())->hasAttrOfType<StringAttr>("aref.pipeline"))
    return fn.emitError("expected a scheduled ARef function");

  if (!programs.empty()) {
    aref::ProgramOp prog = *programs.begin();
    if (auto a = prog->getAttrOfType<StringAttr>("aref.pipeline"))
      reqPipeline = a.str();
    if (auto a = prog->getAttrOfType<StringAttr>("aref.order"))
      reqOrder = a.str();
    if (auto a = prog->getAttrOfType<IntegerAttr>("aref.tile_m"))
      logicalTm = a.getInt();
    if (auto a = prog->getAttrOfType<IntegerAttr>("aref.tile_n"))
      logicalTn = a.getInt();
    if (auto a = prog->getAttrOfType<IntegerAttr>("aref.depth"))
      logicalDepth = a.getInt();
    if (auto a = prog->getAttrOfType<IntegerAttr>("aref.window"))
      logicalWindow = a.getInt();
    if (auto a = prog->getAttrOfType<BoolAttr>("aref.reuse"))
      logicalReuse = a.getValue();
  }

  bool intra =
      logicalDepth > 1 && (reqPipeline == "intra" || reqPipeline == "both");
  bool inter =
      logicalWindow > 1 && (reqPipeline == "inter" || reqPipeline == "both");
  p.pipeline =
      inter ? (intra ? "both" : "inter") : (intra ? "intra" : "serial");
  p.order = reqOrder;
  if (defaultReuse)
    p.resident = logicalReuse && inter;

  if (!p.m || !p.n || sim.traceGraph.nodes.empty())
    return success();

  using Placement = aref::Placement;
  struct TileStats {
    const Placement *seed = nullptr, *input = nullptr, *post = nullptr;
    SmallVector<const Placement *> dots;
  };
  std::map<int64_t, TileStats> tiles;
  int64_t inner = reqOrder == "nm" ? llvm::divideCeil(p.m, logicalTm)
                                   : llvm::divideCeil(p.n, logicalTn);
  int64_t pairs = 0, seeds = 0;
  const auto &where = sim.schedule.placements;
  for (auto [id, node] : llvm::enumerate(sim.traceGraph.nodes)) {
    if (node.resource.empty())
      continue;
    if (node.m < 0 || node.n < 0)
      return fn.emitError(
          "BDL mapping requires a partitionable ARef GEMM program");
    auto &tile = tiles[reqOrder == "nm" ? node.n * inner + node.m
                                        : node.m * inner + node.n];
    if (node.kind == "matmul") {
      if (node.inputA >= 0 && node.inputB >= 0) {
        const Placement &a = where[node.inputA], &b = where[node.inputB];
        pairs += b.sequence < a.sequence ? 1 : -1;
        if (node.panel == 0)
          tile.input = a.sequence < b.sequence ? &a : &b;
      }
      tile.dots.push_back(&where[id]);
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
      auto overlap = llvm::find_if(tile.dots, [&](const Placement *dot) {
        return dot->end > previous->issue;
      });
      const auto *dot =
          overlap == tile.dots.end() ? tile.dots.back() : *overlap;
      double span = std::max<int64_t>(1, dot->end - dot->start);
      double elapsed = previous->issue - dot->start;
      fractions.push_back(std::clamp(elapsed / span, 0., 1.));
    }
    previous = tile.post;
  }

  p.bFirst = pairs > 0;
  p.inputsFirst = seeds > 0;
  if (!fractions.empty()) {
    llvm::sort(fractions);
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
  Option<bool> columnTail{
      *this, "column-tail", llvm::cl::init(false),
      llvm::cl::desc("Retire final two K steps by column before tile handoff")};
  Option<bool> hoistZeroSlice{
      *this, "hoist-zero-slice", llvm::cl::init(false),
      llvm::cl::desc("Initialize DMA slice once for all-2D descriptors")};
  Option<bool> earlyArrival{
      *this, "early-event-arrive", llvm::cl::init(false),
      llvm::cl::desc("Publish matrix prefixes directly after the last access")};
  Option<bool> reuseBRegisters{
      *this, "reuse-b-registers", llvm::cl::init(false),
      llvm::cl::desc("Alternate K direction and carry B across M tiles")};
  Option<std::string> panelPipeline{
      *this, "panel-pipeline", llvm::cl::init("off"),
      llvm::cl::desc("Panel pipeline: off, overlap or vector-c")};
  Option<std::string> gemmSchedule{
      *this, "gemm-schedule", llvm::cl::init("auto"),
      llvm::cl::desc("BDLv1-mini GEMM scheduling policy: auto or legacy")};
  Option<bool> joinCProduct{
      *this, "join-c-product", llvm::cl::init(false),
      llvm::cl::desc("Join C DMA and product stores on E3 in panel overlap")};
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
  Option<std::string> swPipeline{
      *this, "sw-pipeline", llvm::cl::init("off"),
      llvm::cl::desc(
          "Overlap the first input panel with C or select the "
          "previous tile's writeback point: off, early, middle, late")};
  Option<std::string> mode{
      *this, "mode", llvm::cl::init(BDLTargetInfo::mode),
      llvm::cl::desc("serial, double-buffer or merge-ab-drain")};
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
    aref::SimulationResult sim;
    auto spec = source(module, mode.getValue(), strict ? &sim : nullptr);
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
    p.gemmSchedule = gemmSchedule.getValue();
    if (p.gemmSchedule != "auto" && p.gemmSchedule != "legacy") {
      module.emitError("expected gemm-schedule=auto or legacy");
      return signalPassFailure();
    }
    auto fn = cast<func::FuncOp>(module.getBody()->front());
    p.pipeline = pipeline.getValue();
    p.order = order.getValue();
    p.eventConsumer = eventConsumer.getValue();
    p.panelPipeline = panelPipeline.getValue();
    p.joinCProduct = joinCProduct;
    p.reuseBRegisters = reuseBRegisters;
    p.hoistZeroSlice = hoistZeroSlice;
    if ((columnTail || reuseBRegisters) && !p.overlap()) {
      module.emitError(
          "column-tail and reuse-b-registers require panel overlap");
      return signalPassFailure();
    }
    // Fill a complete Acc file while retaining a second pair of A operands.
    // Preserve explicit physical requests and fall back for partial outputs.
    const bool automaticGeometry =
        p.gemmSchedule == "auto" && p.nk && p.init && !p.inplace && !p.relu &&
        p.m > 0 && p.n > 0 && p.k > BDLTargetInfo::mmaK &&
        p.m % (2 * BDLTargetInfo::mmaM) == 0 &&
        p.n % (4 * BDLTargetInfo::mmaN) == 0 &&
        (p.m > 2 * BDLTargetInfo::mmaM || p.n > 4 * BDLTargetInfo::mmaN);
    if (automaticGeometry || p.vectorC()) {
      if (!tn.hasValue() && (!groups.hasValue() || p.groups == 1))
        p.tn = 4 * BDLTargetInfo::mmaN;
      if (!groups.hasValue())
        p.groups = 1;
      if (!tk.hasValue()) {
        p.tk = BDLTargetInfo::mmaK;
        while (p.tk < p.k &&
               p.tk < BDLTargetInfo::pageSize / BDLTargetInfo::mmaM)
          p.tk *= 2;
      }
    }
    if (p.vectorAdd()) {
      // Apply physical defaults before projecting the logical schedule.
      // Keep explicit overrides for the scheduler's legality checks.
      if (!tn.hasValue())
        p.tn = 64;
      if (!groups.hasValue())
        p.groups = 1;
      if (!eventConsumer.hasValue())
        p.eventConsumer = "rvv";
      if (!strict && !pipeline.hasValue())
        p.pipeline = "both";
    } else if (p.panelPipeline != "off") {
      module.emitError("expected panel-pipeline=off, overlap or vector-c");
      return signalPassFailure();
    }

    auto progs = fn.getOps<aref::ProgramOp>();
    bool hasReuseAttr =
        !progs.empty() &&
        (*progs.begin())->getAttrOfType<BoolAttr>("aref.reuse") &&
        (*progs.begin())->getAttrOfType<BoolAttr>("aref.reuse").getValue();
    p.resident =
        resident.hasValue() ? resident.getValue() : (p.inter() || hasReuseAttr);

    if constexpr (strict) {
      if (pipeline.hasValue() || order.hasValue()) {
        module.emitError("set pipeline and order on --convert-contract-to-aref "
                         "before --bdl-map");
        return signalPassFailure();
      }
      if (failed(project(fn, sim, p, !resident.hasValue())))
        return signalPassFailure();
    } else {
      if (p.pipeline.empty() && order.hasValue()) {
        module.emitError("order requires a pipeline");
        return signalPassFailure();
      }
      if (p.pipeline.empty() && !mode.hasValue() && !depth.hasValue() &&
          !progs.empty()) {
        int64_t maxInputDepth = 0;
        for (auto create :
             (*progs.begin()).getBody().front().getOps<aref::CreateOp>()) {
          bool isI8Input = llvm::any_of(
              create.getRef().getType().getSlotTypes(), [](MemRefType ty) {
                return ty.getElementType().isSignlessInteger(8);
              });
          if (isI8Input)
            maxInputDepth =
                std::max(maxInputDepth, create.getRef().getType().getDepth());
        }
        auto progPipeline =
            (*progs.begin())->getAttrOfType<StringAttr>("aref.pipeline");
        if ((maxInputDepth == 1 && spec->k > 0) ||
            (progPipeline && progPipeline.getValue() == "serial"))
          p.mode = "serial";
      }
    }

    if (p.pipeline == "inter" && p.mode == "merge-ab-drain") {
      module.emitError("merged drain requires panel pipelining");
      return signalPassFailure();
    }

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
    const bool explicitSchedule =
        drainAt.hasValue() || prefetchAt.hasValue() || writebackAt.hasValue() ||
        writebackWaitAt.hasValue() || inputStages.hasValue() ||
        accGroups.hasValue() || interleaveCD.hasValue() ||
        inputEvents.hasValue() || pinFirstA.hasValue() || directCD.hasValue() ||
        lastUse.hasValue() || accHandoff.hasValue() || deferDrain.hasValue() ||
        waitPlacement.hasValue() || swPipeline.hasValue();
    const bool automaticPipeline =
        automaticGeometry && !explicitSchedule && !p.vectorAdd() &&
        p.pipeline == "both" && p.order == "nm" && p.resident &&
        p.mode == "double-buffer" && p.depth == 2 && p.groups == 1 &&
        p.tk > 0 && p.tm == 2 * BDLTargetInfo::mmaM &&
        p.tn == 4 * BDLTargetInfo::mmaN &&
        (!eventConsumer.hasValue() || p.eventConsumer == "rvv");
    if (automaticPipeline) {
      BDLPlan candidate = p;
      candidate.eventConsumer = "rvv";
      Layout layout(candidate);
      if (!panelPipeline.hasValue() && layout.supportsPanelGroups() &&
          candidate.banks == "split") {
        candidate.panelPipeline = "overlap";
      } else if (layout.panels() == 1 &&
                 (!banks.hasValue() || candidate.banks == "colored")) {
        const int64_t rows = candidate.tm / BDLTargetInfo::mmaM;
        const int64_t cols = candidate.tn / BDLTargetInfo::mmaN;
        const int64_t steps = candidate.tk / BDLTargetInfo::mmaK;
        const int64_t accs = rows * cols;
        candidate.deferDrain = true;
        candidate.inputStages = 3;
        candidate.banks = "colored";
        candidate.inputEvents = "merged";
        candidate.lastUse = true;
        candidate.accHandoff = rows;
        candidate.drainAt = std::min(3 * accs, accs * (steps - 1));
        candidate.prefetchAt = cols;
        candidate.writebackAt = candidate.drainAt;
        candidate.writebackWaitAt = cols;
      }
      // Accept a default only after the same resource and lifetime proof
      // used for explicitly requested schedules has succeeded.
      if (selectAutomaticGemmSchedule(candidate, !resident.hasValue()))
        p = std::move(candidate);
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
    SoftwarePipeline sw = SoftwarePipeline::Off;
    if (swPipeline == "early")
      sw = SoftwarePipeline::Early;
    else if (swPipeline == "middle")
      sw = SoftwarePipeline::Middle;
    else if (swPipeline == "late")
      sw = SoftwarePipeline::Late;
    else if (swPipeline != "off") {
      module.emitError("expected sw-pipeline=off, early, middle or late");
      return signalPassFailure();
    }
    if (std::string error = schedule(p, !resident.hasValue(), placement, sw,
                                     earlyArrival, columnTail);
        !error.empty()) {
      module.emitError("cannot plan BDL GEMM: ") << error;
      return signalPassFailure();
    }
    writePlan(module, p);
    if (!p.pipeline.empty() || strict)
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
