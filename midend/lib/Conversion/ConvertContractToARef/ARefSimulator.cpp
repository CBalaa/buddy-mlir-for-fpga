//===- ARefSimulator.cpp - In-order multi-stream Triton-style simulator ---===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "Analysis/ARefSimulator.h"
#include "ARef/ARef.h"
#include "ARefReport.h"
#include "Analysis/ARefGemm.h"
#include "Analysis/KernelContract.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <unordered_map>

using namespace mlir;

namespace buddy::aref {
namespace {

using Tick = int64_t;
using Id = int64_t;
constexpr Tick kNever = std::numeric_limits<Tick>::max();

Tick ceilDiv(Tick n, Tick d) { return n / d + (n % d != 0); }

struct BackingStorage {
  int64_t argIndex = -1;
  bool noAlias = false;
  bool mayHaveWriteConflict = false;
  int64_t channelId = -1;
  int64_t slotIndex = -1;
  int64_t bufferIndex = 0;
  unsigned elementBytes = 1;
  std::vector<int64_t> shape;
  std::vector<uint8_t> *externalBytes = nullptr;
  std::vector<uint8_t> ownedBytes;
  std::unordered_map<int64_t, int32_t> elemReads;
  std::unordered_map<int64_t, int32_t> elemWrites;

  uint8_t *data() {
    return externalBytes ? externalBytes->data() : ownedBytes.data();
  }
  const uint8_t *data() const {
    return externalBytes ? externalBytes->data() : ownedBytes.data();
  }
  size_t byteSize() const {
    return externalBytes ? externalBytes->size() : ownedBytes.size();
  }
};

struct RuntimeView {
  int64_t backingId = -1;
  int64_t offset = 0; // in elements
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  std::vector<int64_t> rootOffsets;
  bool transposedRoot = false;
  bool unitStepFromRoot = true;
  unsigned elementBytes = 1;
};

bool viewsDisjointOnSameBacking(const RuntimeView &a, const RuntimeView &b) {
  if (a.backingId != b.backingId)
    return true;
  if (!a.unitStepFromRoot || !b.unitStepFromRoot ||
      a.transposedRoot != b.transposedRoot ||
      a.rootOffsets.size() != b.rootOffsets.size())
    return false;
  for (size_t d = 0; d < a.sizes.size(); ++d) {
    if (a.sizes[d] == 0 || b.sizes[d] == 0)
      return true;
    if (a.rootOffsets[d] + a.sizes[d] <= b.rootOffsets[d] ||
        b.rootOffsets[d] + b.sizes[d] <= a.rootOffsets[d])
      return true;
  }
  return false;
}

struct RuntimeSlot {
  enum State { Empty, Producing, Full, Consuming } state = Empty;
  std::string name;
  std::vector<int64_t> backingIds;
  std::vector<Id> lastProducerTasks;
  // Hardware mbarrier-style parity phases (both start at 1).
  int64_t emptyPhase = 1;
  int64_t fullPhase = 1;
  int64_t emptyPending = 1;
  Id generation = -1;
  Id completedStoreGeneration = -1;
  Id completedStoreNode = -1;
  Id expected = 1;
  Id remaining = 0;
  std::set<Id> activeReaders;
  bool writerActive = false;
  Id lastPublishNode = -1;
  std::vector<Id> lastReleaseNodes;
  int64_t tileM = -1, tileN = -1;
  SmallVector<Id, 2> unlocatedTasks;
  std::vector<std::vector<RuntimeView>> publishedRegions;
};

struct RuntimeChannel {
  Id id = -1;
  CreateOp op;
  std::string role;
  int64_t depth = 1;
  int64_t numConsumers = 1;
  Id nextGeneration = 0;
  SmallVector<MemRefType> slotTypes;
  SmallVector<unsigned> elementBytes;
  std::vector<RuntimeSlot> slots;
};

struct TokenRecord {
  Id id = -1;
  bool isPut = false;
  Id channelId = -1;
  int64_t stage = 0;
  Id generation = 0;
  Id readerId = -1;
  Id enterNodeId = -1;
  bool active = true;
  std::vector<Id> taskUses;
  std::vector<Id> seedDeps;
};

struct PendingArrival {
  enum Kind { Publish, Release } kind = Publish;
  Operation *exitOp = nullptr;
  Id channelId = -1;
  int64_t stage = 0;
  Id generation = 0;
  Id readerId = -1;
  Id enterNodeId = -1;
  std::vector<Id> waitTasks;
  std::vector<Id> extraDeps;
  int64_t m = -1, n = -1, panel = -1;
};

struct StagedWrite {
  RuntimeView target;
  std::vector<uint8_t> data;
};

struct InFlightFunctional {
  std::vector<std::pair<int64_t, int64_t>> readElems;
  std::vector<std::pair<int64_t, int64_t>> writeElems;
  std::vector<StagedWrite> writes;
};

struct Frame {
  enum Kind { StreamRoot, LoopBody, IfBranch } kind = StreamRoot;
  Block *block = nullptr;
  Block::iterator it;
  scf::ForOp loopOp;
  int64_t iv = 0, ub = 0, step = 1;
  bool unsignedCmp = false;
  scf::IfOp ifOp;
};

struct RingCursor {
  int64_t stage = 0;
  int64_t phase = 0;

  RingCursor next(int64_t depth) const {
    if (depth <= 1)
      return {0, phase ^ 1};
    int64_t s = stage + 1;
    if (s == depth)
      return {0, phase ^ 1};
    return {s, phase};
  }
};

struct TrackedAccess {
  Id tid = -1;
  RuntimeView view;
};

struct StreamInterpreter {
  std::string resource;
  std::string engine;
  int64_t issuer = 0;
  WithOp streamOp;
  std::vector<Frame> stack;

  DenseMap<Value, int64_t> scalars;
  DenseMap<Value, RuntimeView> views;
  DenseMap<Value, Id> tokens;

  // Cyclic (stage, phase) cursors per channel (Put starts at {S-1, 0}, Get at
  // {S-1, 1}, matching Triton NVWS AssignStagePhase).
  std::unordered_map<Id, RingCursor> putCursors;
  std::unordered_map<Id, RingCursor> getCursors;

  // Intra-stream memory hazard scoreboard so in-order streams automatically
  // enforce RAW/WAW/WAR dependencies without per-op completion tokens.
  std::unordered_map<int64_t, SmallVector<TrackedAccess, 2>> recentWrites;
  std::unordered_map<int64_t, SmallVector<TrackedAccess, 4>> recentReads;

  std::vector<Id> fifo;
  Id inflight = 0;
  int64_t pcCounter = 0;
  Id controlDependency = -1;
  std::string waitReason;

  bool finished() const { return stack.empty(); }
  Id capacity(const Resource &r) const {
    return std::min(r.queueDepth - static_cast<Id>(fifo.size()),
                    r.maxInflight - inflight);
  }
};

struct EngineState {
  const Resource &r;
  std::vector<StreamInterpreter> issuers;
  std::vector<Tick> unitAvailable;
  std::vector<Tick> unitEnd;
  double busy = 0, service = 0;

  explicit EngineState(const Resource &r)
      : r(r), issuers(r.getTotalIssuers()), unitAvailable(r.numUnits, 0),
        unitEnd(r.numUnits, 0) {}
};

int64_t readScalarInt(const uint8_t *ptr, unsigned bytes, bool isSigned) {
  if (bytes == 1)
    return isSigned
               ? static_cast<int64_t>(*reinterpret_cast<const int8_t *>(ptr))
               : static_cast<int64_t>(*ptr);
  if (bytes == 2) {
    uint16_t v = 0;
    std::memcpy(&v, ptr, 2);
    return isSigned ? static_cast<int64_t>(static_cast<int16_t>(v))
                    : static_cast<int64_t>(v);
  }
  if (bytes == 4) {
    uint32_t v = 0;
    std::memcpy(&v, ptr, 4);
    return isSigned ? static_cast<int64_t>(static_cast<int32_t>(v))
                    : static_cast<int64_t>(v);
  }
  int64_t v = 0;
  std::memcpy(&v, ptr, 8);
  return v;
}

void writeScalarInt(uint8_t *ptr, unsigned bytes, int64_t val) {
  if (bytes == 1) {
    uint8_t v = static_cast<uint8_t>(val);
    std::memcpy(ptr, &v, 1);
  } else if (bytes == 2) {
    uint16_t v = static_cast<uint16_t>(val);
    std::memcpy(ptr, &v, 2);
  } else if (bytes == 4) {
    uint32_t v = static_cast<uint32_t>(val);
    std::memcpy(ptr, &v, 4);
  } else {
    std::memcpy(ptr, &val, 8);
  }
}

bool isHardwareWorkOp(Operation *op, const StreamInterpreter &st) {
  if (isa<linalg::LinalgOp>(op))
    return true;
  if (auto copy = dyn_cast<memref::CopyOp>(op)) {
    if (st.resource == "matrix")
      return false; // Zero-latency internal SPM->ACC seed transfer on @rvm.
    return true;
  }
  return false;
}

class ProgramSimulator {
  func::FuncOp fn;
  ProgramOp program;
  Machine machine;
  std::vector<SimTensor> *tensors = nullptr;
  bool timingIndependent = false;

  std::vector<BackingStorage> backings;
  DenseMap<Value, Id> channelMap;
  std::vector<RuntimeChannel> channels;
  std::vector<TokenRecord> tokenRecords;
  std::vector<PendingArrival> pendingArrivals;

  DenseMap<Value, int64_t> globalScalars;
  DenseMap<Value, RuntimeView> globalViews;

  std::map<std::string, EngineState> engines;
  Graph graph;
  Schedule schedule;
  std::vector<bool> taskCompleted;
  DenseMap<Id, Operation *> taskOps;
  DenseMap<Id, DenseMap<Value, RuntimeView>> taskViews;
  DenseMap<Id, DenseMap<Value, int64_t>> taskScalars;
  DenseMap<Id, InFlightFunctional> inFlightData;

  using Event = std::pair<Tick, Id>;
  std::priority_queue<Event, std::vector<Event>, std::greater<Event>> events;
  Id nextReaderId = 1;
  Id sequence = 0;
  Tick now = 0;

  int64_t logicalTm = 32, logicalTn = 32;
  int64_t fullM = 0, fullN = 0, fullK = 0;
  bool looksLikeGemm = false;
  DenseMap<int64_t, int64_t> panelByK;
  bool argsDisjoint = false;

  struct UnmanagedAccess {
    Id tid = -1;
    RuntimeView view;
    bool write = false;
  };
  std::map<std::tuple<int64_t, int64_t, int64_t>,
           SmallVector<UnmanagedAccess, 2>>
      gridUnmanaged;
  std::vector<UnmanagedAccess> fallbackUnmanaged;

public:
  ProgramSimulator(func::FuncOp fn, ProgramOp program, const Machine &m,
                   std::vector<SimTensor> *tensors, bool timingIndependent)
      : fn(fn), program(program), machine(m), tensors(tensors),
        timingIndependent(timingIndependent) {
    for (const auto &[name, r] : machine.resources)
      engines.try_emplace(name, r);
  }

  LogicalResult initialize() {
    if (auto attr = program->getAttrOfType<IntegerAttr>("aref.tile_m"))
      logicalTm = std::max<int64_t>(1, attr.getInt());
    if (auto attr = program->getAttrOfType<IntegerAttr>("aref.tile_n"))
      logicalTn = std::max<int64_t>(1, attr.getInt());

    if (tensors && tensors->size() != fn.getNumArguments())
      return fn.emitError("functional ARef simulation argument count mismatch");

    if (program->hasAttr("aref.pipeline"))
      argsDisjoint = true;
    if (ModuleOp mod = fn->getParentOfType<ModuleOp>()) {
      if (mod->hasAttr("contract.version") &&
          SymbolTable::symbolKnownUseEmpty(fn, mod))
        argsDisjoint = true;
      else if (auto abiAttr =
                   mod->getAttrOfType<DictionaryAttr>("contract.abi"))
        argsDisjoint = abiAttr.get("args_disjoint") ==
                       BoolAttr::get(fn.getContext(), true);
    }

    // Bind function arguments.
    for (auto [idx, arg] : llvm::enumerate(fn.getArguments())) {
      auto mr = dyn_cast<MemRefType>(arg.getType());
      if (!mr || !mr.hasStaticShape())
        continue;
      unsigned elemBytes = std::max<unsigned>(
          1, llvm::divideCeil(mr.getElementTypeBitWidth(), 8));
      BackingStorage store;
      store.argIndex = static_cast<int64_t>(idx);
      store.noAlias =
          fn.getArgAttrOfType<UnitAttr>(idx, "llvm.noalias") != nullptr;
      store.elementBytes = elemBytes;
      store.shape.assign(mr.getShape().begin(), mr.getShape().end());
      SmallVector<int64_t> strides;
      int64_t offset = 0;
      if (failed(mr.getStridesAndOffset(strides, offset)))
        return fn.emitError("unsupported non-strided function argument memref");
      if (tensors)
        store.externalBytes = &(*tensors)[idx].bytes;
      int64_t backingId = static_cast<int64_t>(backings.size());
      backings.push_back(std::move(store));

      bool injectiveRoot = mr.getLayout().isIdentity();
      if (!injectiveRoot && mr.getRank() == 2 && offset == 0) {
        injectiveRoot = (strides[0] >= mr.getDimSize(1) && strides[1] == 1) ||
                        (strides[0] == 1 && strides[1] >= mr.getDimSize(0));
      }

      RuntimeView view;
      view.backingId = backingId;
      view.offset = offset;
      view.sizes.assign(mr.getShape().begin(), mr.getShape().end());
      if (tensors && !(*tensors)[idx].strides.empty())
        view.strides = (*tensors)[idx].strides;
      else
        view.strides.assign(strides.begin(), strides.end());
      view.rootOffsets.assign(mr.getRank(), 0);
      view.unitStepFromRoot = injectiveRoot;
      view.elementBytes = elemBytes;
      globalViews[arg] = std::move(view);
    }

    if (timingIndependent) {
      auto peelRoot = [](Value v) {
        while (true) {
          if (auto view = v.getDefiningOp<ViewLikeOpInterface>())
            v = view.getViewSource();
          else if (auto tr = v.getDefiningOp<memref::TransposeOp>())
            v = tr.getIn();
          else
            break;
        }
        return v;
      };
      bool anyNonNoAliasArgWritten = false;
      auto markWrittenValue = [&](Value v) {
        Value r = peelRoot(v);
        auto it = globalViews.find(r);
        if (it == globalViews.end())
          return;
        BackingStorage &bs = backings[it->second.backingId];
        bs.mayHaveWriteConflict = true;
        if (bs.argIndex >= 0 && !bs.noAlias)
          anyNonNoAliasArgWritten = true;
      };
      program.walk([&](Operation *op) {
        if (auto cp = dyn_cast<memref::CopyOp>(op))
          markWrittenValue(cp.getTarget());
        else if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op))
          for (Value init : linalgOp.getDpsInits())
            if (isa<BaseMemRefType>(init.getType()))
              markWrittenValue(init);
      });
      if (!argsDisjoint && anyNonNoAliasArgWritten) {
        for (BackingStorage &bs : backings)
          if (bs.argIndex >= 0 && !bs.noAlias)
            bs.mayHaveWriteConflict = true;
      }
    }

    if (fn.getNumArguments() == 3 || fn.getNumArguments() == 4) {
      auto aTy = dyn_cast<MemRefType>(fn.getArgument(0).getType());
      auto outTy = dyn_cast<MemRefType>(fn.getArguments().back().getType());
      if (aTy && outTy && aTy.getRank() == 2 && outTy.getRank() == 2 &&
          aTy.hasStaticShape() && outTy.hasStaticShape()) {
        fullM = outTy.getDimSize(0);
        fullN = outTy.getDimSize(1);
        fullK = aTy.getDimSize(1);
        looksLikeGemm = aTy.getElementType().isSignlessInteger(8) &&
                        outTy.getElementType().isSignlessInteger(32);
      }
    }

    for (Operation &op : fn.front()) {
      if (&op == program.getOperation())
        break;
      if (failed(evalGlobalPureOp(&op)))
        return failure();
    }

    // Process ProgramOp body: multi-buffer backing allocs, CreateOp, pure
    // constants/views, and WithOp streams.
    for (Operation &op : program.getBody().front()) {
      if (isa<memref::AllocOp, memref::AllocaOp, memref::DeallocOp>(op)) {
        continue;
      } else if (auto create = dyn_cast<CreateOp>(op)) {
        RefType rt = create.getRef().getType();
        SmallVector<MemRefType> slotTypes = rt.getSlotTypes();

        // Statically determine distinct consumer streams (matching LowerAref).
        DenseSet<Operation *> consumerStreams;
        for (Operation *user : create.getRef().getUsers()) {
          if (isa<GetEnterOp, GetExitOp>(user))
            if (WithOp w = user->getParentOfType<WithOp>())
              consumerStreams.insert(w.getOperation());
        }
        int64_t numConsumers =
            std::max<int64_t>(1, static_cast<int64_t>(consumerStreams.size()));

        RuntimeChannel ch;
        ch.id = static_cast<Id>(channels.size());
        ch.op = create;
        if (auto r = create->getAttrOfType<StringAttr>("aref.role"))
          ch.role = r.str();
        ch.depth = rt.getDepth();
        ch.numConsumers = numConsumers;
        ch.slotTypes = slotTypes;
        for (MemRefType st : slotTypes)
          ch.elementBytes.push_back(std::max<unsigned>(
              1, llvm::divideCeil(st.getElementTypeBitWidth(), 8)));
        ch.slots.resize(ch.depth);

        std::string prefix =
            !ch.role.empty() ? ch.role : ("ch" + std::to_string(ch.id));
        if (!ch.role.empty()) {
          int sameRoleCount = 0;
          for (const auto &prev : channels)
            if (prev.role == ch.role)
              ++sameRoleCount;
          if (sameRoleCount > 0)
            prefix += std::to_string(sameRoleCount);
        }

        for (int64_t s = 0; s < ch.depth; ++s) {
          RuntimeSlot &slot = ch.slots[s];
          slot.name = prefix + "[" + std::to_string(s) + "]";
          slot.emptyPhase = 1;
          slot.fullPhase = 1;
          slot.emptyPending = numConsumers;
          slot.expected = numConsumers;
          slot.backingIds.resize(slotTypes.size());
          slot.lastProducerTasks.assign(slotTypes.size(), -1);
          slot.publishedRegions.resize(slotTypes.size());
          for (size_t bIdx = 0; bIdx < slotTypes.size(); ++bIdx) {
            MemRefType mt = slotTypes[bIdx];
            unsigned eb = ch.elementBytes[bIdx];
            int64_t elems = 1;
            for (int64_t d : mt.getShape())
              elems *= d;
            BackingStorage bs;
            bs.channelId = ch.id;
            bs.slotIndex = s;
            bs.bufferIndex = static_cast<int64_t>(bIdx);
            bs.elementBytes = eb;
            bs.shape.assign(mt.getShape().begin(), mt.getShape().end());
            if (tensors)
              bs.ownedBytes.assign(static_cast<size_t>(elems) * eb, 0);
            int64_t bid = static_cast<int64_t>(backings.size());
            backings.push_back(std::move(bs));
            slot.backingIds[bIdx] = bid;
          }
        }
        channelMap[create.getRef()] = ch.id;
        channels.push_back(std::move(ch));
      } else if (auto streamOp = dyn_cast<WithOp>(op)) {
        auto resName = resolveStreamResource(streamOp, machine);
        if (failed(resName))
          return failure();
        EngineState &eng = engines.at(*resName);
        int64_t issuer = resolveStreamIssuer(streamOp, machine);
        StreamInterpreter &st = eng.issuers[issuer];
        st.resource = *resName;
        st.engine = streamOp.getEngine().str();
        st.issuer = issuer;
        st.streamOp = streamOp;
        st.scalars = globalScalars;
        st.views = globalViews;
        for (const RuntimeChannel &ch : channels) {
          st.putCursors[ch.id] = RingCursor{ch.depth - 1, 0};
          st.getCursors[ch.id] = RingCursor{ch.depth - 1, 1};
        }
        Block &b = streamOp.getBody().front();
        if (!b.empty())
          st.stack.push_back(
              Frame{Frame::StreamRoot, &b, b.begin(), {}, 0, 0, 1, false, {}});
      } else if (failed(evalGlobalPureOp(&op))) {
        return failure();
      }
    }
    return success();
  }

  LogicalResult run(SimulationResult &out) {
    if (failed(initialize()))
      return failure();

    for (;;) {
      if (failed(retireAndPump()))
        return failure();
      if (allDone())
        break;

      for (auto &[resName, eng] : engines) {
        if (failed(dispatchEngine(eng)))
          return failure();
        if (failed(issueEngineHeads(resName, eng)))
          return failure();
      }
      if (failed(retireAndPump()))
        return failure();
      if (allDone())
        break;

      Tick next = computeNextTimestamp();
      if (next == kNever)
        return reportDeadlock();
      accumulateStalls(next - now);
      now = next;
    }

    for (const auto &tr : tokenRecords) {
      if (tr.active)
        return program.emitOpError("unclosed ARef enter region at exit");
    }
    if (!pendingArrivals.empty())
      return program.emitOpError("pending ARef barrier arrival at exit");
    for (auto &ch : channels) {
      for (const auto &s : ch.slots) {
        if (s.state != RuntimeSlot::Empty)
          return ch.op.emitOpError("ARef channel exited without complete "
                                   "consumer releases on ")
                 << s.name;
      }
    }

    finalizeMetrics();
    out.machine = machine;
    out.traceGraph = graph;
    out.schedule = schedule;
    out.report = buildReportJson();
    return success();
  }

private:
  bool isTaskDone(Id id) const {
    return id < 0 ||
           (id < static_cast<Id>(taskCompleted.size()) && taskCompleted[id]);
  }

  bool happensBefore(Id earlier, Id later) const {
    if (earlier < 0 || later <= earlier)
      return false;
    SmallVector<Id, 32> stack{later};
    DenseSet<Id> seen;
    seen.insert(later);
    while (!stack.empty()) {
      Id cur = stack.pop_back_val();
      for (Id d : graph.nodes[cur].deps) {
        if (d == earlier)
          return true;
        if (d > earlier && seen.insert(d).second)
          stack.push_back(d);
      }
    }
    return false;
  }

  Id appendNode(Node n, Placement p, bool alreadyDone) {
    Id id = static_cast<Id>(graph.nodes.size());
    llvm::sort(n.deps);
    n.deps.erase(std::unique(n.deps.begin(), n.deps.end()), n.deps.end());
    graph.nodes.push_back(std::move(n));
    schedule.placements.push_back(p);
    taskCompleted.push_back(alreadyDone);
    return id;
  }

  LogicalResult evalPureOp(Operation *op, DenseMap<Value, int64_t> &scalars,
                           DenseMap<Value, RuntimeView> &views) {
    auto getInt = [&](Value v, int64_t &outVal) -> LogicalResult {
      if (auto c = getConstantIntValue(v)) {
        outVal = *c;
        return success();
      }
      auto it = scalars.find(v);
      if (it == scalars.end())
        return op->emitError("unrecognized scalar value in ARef simulator");
      outVal = it->second;
      return success();
    };
    auto getOfr = [&](OpFoldResult ofr, int64_t &outVal) -> LogicalResult {
      if (auto c = getConstantIntValue(ofr)) {
        outVal = *c;
        return success();
      }
      return getInt(cast<Value>(ofr), outVal);
    };

    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      if (auto attr = dyn_cast<IntegerAttr>(c.getValue()))
        scalars[c.getResult()] = attr.getValue().getSExtValue();
      return success();
    }
    if (auto bin = dyn_cast<arith::AddIOp>(op)) {
      int64_t a, b;
      if (failed(getInt(bin.getLhs(), a)) || failed(getInt(bin.getRhs(), b)))
        return failure();
      scalars[bin.getResult()] = static_cast<int64_t>(static_cast<uint64_t>(a) +
                                                      static_cast<uint64_t>(b));
      return success();
    }
    if (auto bin = dyn_cast<arith::SubIOp>(op)) {
      int64_t a, b;
      if (failed(getInt(bin.getLhs(), a)) || failed(getInt(bin.getRhs(), b)))
        return failure();
      scalars[bin.getResult()] = static_cast<int64_t>(static_cast<uint64_t>(a) -
                                                      static_cast<uint64_t>(b));
      return success();
    }
    if (auto bin = dyn_cast<arith::MulIOp>(op)) {
      int64_t a, b;
      if (failed(getInt(bin.getLhs(), a)) || failed(getInt(bin.getRhs(), b)))
        return failure();
      scalars[bin.getResult()] = static_cast<int64_t>(static_cast<uint64_t>(a) *
                                                      static_cast<uint64_t>(b));
      return success();
    }
    if (auto bin = dyn_cast<arith::XOrIOp>(op)) {
      int64_t a, b;
      if (failed(getInt(bin.getLhs(), a)) || failed(getInt(bin.getRhs(), b)))
        return failure();
      scalars[bin.getResult()] = static_cast<int64_t>(static_cast<uint64_t>(a) ^
                                                      static_cast<uint64_t>(b));
      return success();
    }
    if (auto bin = dyn_cast<arith::AndIOp>(op)) {
      int64_t a, b;
      if (failed(getInt(bin.getLhs(), a)) || failed(getInt(bin.getRhs(), b)))
        return failure();
      scalars[bin.getResult()] = static_cast<int64_t>(static_cast<uint64_t>(a) &
                                                      static_cast<uint64_t>(b));
      return success();
    }
    if (auto bin = dyn_cast<arith::OrIOp>(op)) {
      int64_t a, b;
      if (failed(getInt(bin.getLhs(), a)) || failed(getInt(bin.getRhs(), b)))
        return failure();
      scalars[bin.getResult()] = static_cast<int64_t>(static_cast<uint64_t>(a) |
                                                      static_cast<uint64_t>(b));
      return success();
    }
    if (auto bin = dyn_cast<arith::DivUIOp>(op)) {
      int64_t a, b;
      if (failed(getInt(bin.getLhs(), a)) || failed(getInt(bin.getRhs(), b)))
        return failure();
      if (b == 0)
        return op->emitError("division by zero in ARef index expression");
      scalars[bin.getResult()] = static_cast<int64_t>(static_cast<uint64_t>(a) /
                                                      static_cast<uint64_t>(b));
      return success();
    }
    if (auto bin = dyn_cast<arith::DivSIOp>(op)) {
      int64_t a, b;
      if (failed(getInt(bin.getLhs(), a)) || failed(getInt(bin.getRhs(), b)))
        return failure();
      if (b == 0 || (a == INT64_MIN && b == -1))
        return op->emitError(
            "invalid signed division in ARef index expression");
      scalars[bin.getResult()] = a / b;
      return success();
    }
    if (auto bin = dyn_cast<arith::RemUIOp>(op)) {
      int64_t a, b;
      if (failed(getInt(bin.getLhs(), a)) || failed(getInt(bin.getRhs(), b)))
        return failure();
      if (b == 0)
        return op->emitError("remainder by zero in ARef index expression");
      scalars[bin.getResult()] = static_cast<int64_t>(static_cast<uint64_t>(a) %
                                                      static_cast<uint64_t>(b));
      return success();
    }
    if (auto bin = dyn_cast<arith::RemSIOp>(op)) {
      int64_t a, b;
      if (failed(getInt(bin.getLhs(), a)) || failed(getInt(bin.getRhs(), b)))
        return failure();
      if (b == 0 || (a == INT64_MIN && b == -1))
        return op->emitError(
            "invalid signed remainder in ARef index expression");
      scalars[bin.getResult()] = a % b;
      return success();
    }
    if (auto bin = dyn_cast<arith::MinSIOp>(op)) {
      int64_t a, b;
      if (failed(getInt(bin.getLhs(), a)) || failed(getInt(bin.getRhs(), b)))
        return failure();
      scalars[bin.getResult()] = std::min(a, b);
      return success();
    }
    if (auto bin = dyn_cast<arith::MinUIOp>(op)) {
      int64_t a, b;
      if (failed(getInt(bin.getLhs(), a)) || failed(getInt(bin.getRhs(), b)))
        return failure();
      scalars[bin.getResult()] = static_cast<int64_t>(
          std::min(static_cast<uint64_t>(a), static_cast<uint64_t>(b)));
      return success();
    }
    if (auto bin = dyn_cast<arith::MaxSIOp>(op)) {
      int64_t a, b;
      if (failed(getInt(bin.getLhs(), a)) || failed(getInt(bin.getRhs(), b)))
        return failure();
      scalars[bin.getResult()] = std::max(a, b);
      return success();
    }
    if (auto bin = dyn_cast<arith::MaxUIOp>(op)) {
      int64_t a, b;
      if (failed(getInt(bin.getLhs(), a)) || failed(getInt(bin.getRhs(), b)))
        return failure();
      scalars[bin.getResult()] = static_cast<int64_t>(
          std::max(static_cast<uint64_t>(a), static_cast<uint64_t>(b)));
      return success();
    }
    if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
      int64_t a, b;
      if (failed(getInt(cmp.getLhs(), a)) || failed(getInt(cmp.getRhs(), b)))
        return failure();
      uint64_t ua = static_cast<uint64_t>(a), ub = static_cast<uint64_t>(b);
      bool res = false;
      switch (cmp.getPredicate()) {
      case arith::CmpIPredicate::eq:
        res = a == b;
        break;
      case arith::CmpIPredicate::ne:
        res = a != b;
        break;
      case arith::CmpIPredicate::slt:
        res = a < b;
        break;
      case arith::CmpIPredicate::sle:
        res = a <= b;
        break;
      case arith::CmpIPredicate::sgt:
        res = a > b;
        break;
      case arith::CmpIPredicate::sge:
        res = a >= b;
        break;
      case arith::CmpIPredicate::ult:
        res = ua < ub;
        break;
      case arith::CmpIPredicate::ule:
        res = ua <= ub;
        break;
      case arith::CmpIPredicate::ugt:
        res = ua > ub;
        break;
      case arith::CmpIPredicate::uge:
        res = ua >= ub;
        break;
      }
      scalars[cmp.getResult()] = res ? 1 : 0;
      return success();
    }
    if (auto sel = dyn_cast<arith::SelectOp>(op)) {
      int64_t cond;
      if (failed(getInt(sel.getCondition(), cond)))
        return failure();
      Value chosen = cond ? sel.getTrueValue() : sel.getFalseValue();
      if (isa<IntegerType, IndexType>(chosen.getType())) {
        int64_t v;
        if (failed(getInt(chosen, v)))
          return failure();
        scalars[sel.getResult()] = v;
      } else if (views.count(chosen)) {
        views[sel.getResult()] = views[chosen];
      }
      return success();
    }
    if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp,
            arith::ExtUIOp, arith::TruncIOp>(op)) {
      int64_t v;
      if (failed(getInt(op->getOperand(0), v)))
        return failure();
      scalars[op->getResult(0)] = v;
      return success();
    }
    if (auto tr = dyn_cast<memref::TransposeOp>(op)) {
      auto it = views.find(tr.getIn());
      if (it == views.end())
        return op->emitError("unknown source memref in transpose");
      const RuntimeView &src = it->second;
      RuntimeView dst = src;
      AffineMap perm = tr.getPermutation();
      dst.sizes.resize(perm.getNumResults());
      dst.strides.resize(perm.getNumResults());
      dst.rootOffsets.resize(perm.getNumResults());
      for (unsigned i = 0; i < perm.getNumResults(); ++i) {
        unsigned pos = cast<AffineDimExpr>(perm.getResult(i)).getPosition();
        dst.sizes[i] = src.sizes[pos];
        dst.strides[i] = src.strides[pos];
        dst.rootOffsets[i] = src.rootOffsets[pos];
      }
      dst.transposedRoot = !src.transposedRoot;
      views[tr.getResult()] = std::move(dst);
      return success();
    }
    if (auto sub = dyn_cast<memref::SubViewOp>(op)) {
      auto it = views.find(sub.getSource());
      if (it == views.end())
        return op->emitError("unknown source memref in subview");
      const RuntimeView &src = it->second;
      auto offs = sub.getMixedOffsets();
      auto szs = sub.getMixedSizes();
      auto strs = sub.getMixedStrides();
      if (offs.size() != src.sizes.size())
        return op->emitError("subview rank mismatch");

      RuntimeView dst;
      dst.backingId = src.backingId;
      dst.offset = src.offset;
      dst.transposedRoot = src.transposedRoot;
      dst.unitStepFromRoot = src.unitStepFromRoot;
      dst.elementBytes = src.elementBytes;
      llvm::SmallBitVector dropped = sub.getDroppedDims();
      if (dropped.any())
        dst.unitStepFromRoot = false;
      for (size_t d = 0; d < offs.size(); ++d) {
        int64_t o = 0, s = 0, st = 1;
        if (failed(getOfr(offs[d], o)) || failed(getOfr(szs[d], s)) ||
            failed(getOfr(strs[d], st)))
          return failure();
        if (o < 0 || s < 0 || st <= 0 ||
            (s > 0 && o + (s - 1) * st >= src.sizes[d]))
          return op->emitError("ARef subview slice out of bounds");
        if (st != 1)
          dst.unitStepFromRoot = false;
        dst.offset += o * src.strides[d];
        if (!dropped.test(d)) {
          dst.sizes.push_back(s);
          dst.strides.push_back(src.strides[d] * st);
          dst.rootOffsets.push_back(src.rootOffsets[d] + o);
        }
      }
      views[sub.getResult()] = std::move(dst);
      return success();
    }
    if (auto rc = dyn_cast<memref::ReinterpretCastOp>(op)) {
      auto it = views.find(rc.getSource());
      if (it == views.end())
        return op->emitError("unknown source memref in reinterpret_cast");
      const RuntimeView &src = it->second;
      int64_t off = 0;
      if (failed(getOfr(rc.getMixedOffsets().front(), off)))
        return failure();
      RuntimeView dst;
      dst.backingId = src.backingId;
      dst.offset = off;
      dst.unitStepFromRoot = false;
      dst.elementBytes = src.elementBytes;
      for (OpFoldResult s : rc.getMixedSizes()) {
        int64_t v = 0;
        if (failed(getOfr(s, v)))
          return failure();
        dst.sizes.push_back(v);
        dst.rootOffsets.push_back(0);
      }
      for (OpFoldResult st : rc.getMixedStrides()) {
        int64_t v = 0;
        if (failed(getOfr(st, v)))
          return failure();
        dst.strides.push_back(v);
      }
      views[rc.getResult()] = std::move(dst);
      return success();
    }
    if (auto alloc = dyn_cast<memref::AllocaOp>(op)) {
      MemRefType mt = alloc.getType();
      if (!mt.hasStaticShape() || !mt.getLayout().isIdentity())
        return op->emitError("expected static identity alloca in ARef stream");
      unsigned elemBytes = std::max<unsigned>(
          1, llvm::divideCeil(mt.getElementTypeBitWidth(), 8));
      int64_t elems = 1;
      for (int64_t d : mt.getShape())
        elems *= d;
      BackingStorage bs;
      bs.mayHaveWriteConflict = true;
      bs.elementBytes = elemBytes;
      bs.shape.assign(mt.getShape().begin(), mt.getShape().end());
      if (tensors)
        bs.ownedBytes.assign(static_cast<size_t>(elems) * elemBytes, 0);
      int64_t bid = static_cast<int64_t>(backings.size());
      backings.push_back(std::move(bs));
      SmallVector<int64_t> strides;
      int64_t offset = 0;
      (void)mt.getStridesAndOffset(strides, offset);
      RuntimeView v;
      v.backingId = bid;
      v.offset = 0;
      v.sizes.assign(mt.getShape().begin(), mt.getShape().end());
      v.strides.assign(strides.begin(), strides.end());
      v.rootOffsets.assign(mt.getRank(), 0);
      v.elementBytes = elemBytes;
      views[alloc.getResult()] = std::move(v);
      return success();
    }
    return op->emitError(
               "unsupported synchronous operation in ARef simulator: ")
           << op->getName();
  }

  LogicalResult evalGlobalPureOp(Operation *op) {
    return evalPureOp(op, globalScalars, globalViews);
  }

  RuntimeView makeSlotView(const RuntimeChannel &ch, int64_t stage,
                           size_t bufIdx) const {
    MemRefType mt = ch.slotTypes[bufIdx];
    SmallVector<int64_t> strides;
    int64_t off = 0;
    (void)mt.getStridesAndOffset(strides, off);
    RuntimeView v;
    v.backingId = ch.slots[stage].backingIds[bufIdx];
    v.offset = 0;
    v.sizes.assign(mt.getShape().begin(), mt.getShape().end());
    v.strides.assign(strides.begin(), strides.end());
    v.rootOffsets.assign(mt.getRank(), 0);
    v.elementBytes = ch.elementBytes[bufIdx];
    return v;
  }

  TokenRecord *findActiveTokenForBacking(const StreamInterpreter &st,
                                         int64_t backingId) {
    const BackingStorage &bs = backings[backingId];
    if (bs.channelId < 0)
      return nullptr;
    for (const auto &[tokVal, recId] : st.tokens) {
      if (recId >= 0 && recId < static_cast<Id>(tokenRecords.size())) {
        TokenRecord &tr = tokenRecords[recId];
        if (tr.active && tr.channelId == bs.channelId &&
            tr.stage == bs.slotIndex)
          return &tr;
      }
    }
    return nullptr;
  }

  static bool viewContainedIn(const RuntimeView &sub, const RuntimeView &sup) {
    if (sub.backingId != sup.backingId ||
        sub.unitStepFromRoot != sup.unitStepFromRoot || !sub.unitStepFromRoot ||
        sub.transposedRoot != sup.transposedRoot ||
        sub.rootOffsets.size() != sup.rootOffsets.size())
      return sub.offset == sup.offset && sub.sizes == sup.sizes &&
             sub.strides == sup.strides;
    for (size_t d = 0; d < sub.sizes.size(); ++d) {
      if (sub.sizes[d] == 0)
        return true;
      if (sub.rootOffsets[d] < sup.rootOffsets[d] ||
          sub.rootOffsets[d] + sub.sizes[d] > sup.rootOffsets[d] + sup.sizes[d])
        return false;
    }
    return true;
  }

  // Zero-latency internal SPM->ACC copy on `@rvm` (e.g., seeding `%acc_slot`
  // from `%c_slot`).
  LogicalResult executeInternalMatrixSeed(StreamInterpreter &st,
                                          memref::CopyOp copy) {
    auto sIt = st.views.find(copy.getSource());
    auto dIt = st.views.find(copy.getTarget());
    if (sIt == st.views.end() || dIt == st.views.end())
      return copy.emitOpError("unknown memref operand in internal ARef copy");
    const RuntimeView &src = sIt->second;
    const RuntimeView &dst = dIt->second;
    if (src.sizes != dst.sizes || src.elementBytes != dst.elementBytes)
      return copy.emitOpError("runtime slice shape mismatch in ARef copy");

    const BackingStorage &srcB = backings[src.backingId];
    const BackingStorage &dstB = backings[dst.backingId];
    if (srcB.channelId < 0 || dstB.channelId < 0)
      return copy.emitOpError(
          "matrix stream memref.copy is restricted to channel buffers");

    const RuntimeSlot &srcSlot = channels[srcB.channelId].slots[srcB.slotIndex];
    if (!llvm::any_of(
            srcSlot.publishedRegions[srcB.bufferIndex],
            [&](const RuntimeView &w) { return viewContainedIn(src, w); }))
      return copy.emitOpError("reader uses an unpublished tile view");

    RuntimeSlot &dstSlot = channels[dstB.channelId].slots[dstB.slotIndex];
    dstSlot.publishedRegions[dstB.bufferIndex].push_back(dst);
    if (srcSlot.tileM >= 0) {
      dstSlot.tileM = srcSlot.tileM;
      dstSlot.tileN = srcSlot.tileN;
    }

    TokenRecord *srcTok = findActiveTokenForBacking(st, src.backingId);
    TokenRecord *dstTok = findActiveTokenForBacking(st, dst.backingId);
    if (!srcTok || !dstTok || !dstTok->isPut)
      return copy.emitOpError("tile access without a live ARef region");
    if (srcTok->enterNodeId >= 0)
      dstTok->seedDeps.push_back(srcTok->enterNodeId);
    if (srcSlot.lastProducerTasks[srcB.bufferIndex] >= 0)
      dstTok->seedDeps.push_back(srcSlot.lastProducerTasks[srcB.bufferIndex]);

    if (tensors) {
      const uint8_t *srcBase = backings[src.backingId].data();
      uint8_t *dstBase = backings[dst.backingId].data();
      int64_t total = 1;
      for (int64_t s : src.sizes)
        total *= s;
      std::vector<int64_t> idx(src.sizes.size(), 0);
      for (int64_t linear = 0; linear < total; ++linear) {
        int64_t rem = linear;
        for (int d = static_cast<int>(src.sizes.size()) - 1; d >= 0; --d) {
          idx[d] = src.sizes[d] ? rem % src.sizes[d] : 0;
          rem = src.sizes[d] ? rem / src.sizes[d] : 0;
        }
        int64_t sOff = src.offset, dOff = dst.offset;
        for (size_t d = 0; d < idx.size(); ++d) {
          sOff += idx[d] * src.strides[d];
          dOff += idx[d] * dst.strides[d];
        }
        std::memcpy(dstBase + static_cast<size_t>(dOff) * dst.elementBytes,
                    srcBase + static_cast<size_t>(sOff) * src.elementBytes,
                    src.elementBytes);
      }
    }
    return success();
  }

  LogicalResult fireReadyArrivals(bool &progressed) {
    for (size_t i = 0; i < pendingArrivals.size();) {
      const PendingArrival &pa = pendingArrivals[i];
      if (!llvm::all_of(pa.waitTasks,
                        [&](Id tid) { return isTaskDone(tid); })) {
        ++i;
        continue;
      }
      RuntimeChannel &ch = channels[pa.channelId];
      RuntimeSlot &s = ch.slots[pa.stage];
      Node n;
      n.buffer = s.name;
      n.slot = pa.stage;
      n.generation = pa.generation;
      n.readers = s.expected;
      n.m = pa.m;
      n.n = pa.n;
      n.panel = pa.panel;
      n.deps = pa.waitTasks;
      llvm::append_range(n.deps, pa.extraDeps);
      if (pa.enterNodeId >= 0)
        n.deps.push_back(pa.enterNodeId);

      if (pa.kind == PendingArrival::Publish) {
        if (s.state != RuntimeSlot::Producing || s.generation != pa.generation)
          return emitError(pa.exitOp->getLoc(),
                           "Full arrival on non-Producing ARef slot ")
                 << s.name;
        n.kind = "publish";
        n.source = ch.id;
        s.state = RuntimeSlot::Full;
        s.writerActive = false;
        s.fullPhase ^= 1;
        Id pid = appendNode(std::move(n),
                            {-1, -1, now, now, now, now, sequence++, 0, 0},
                            /*alreadyDone=*/true);
        s.lastPublishNode = pid;
      } else {
        if (s.state != RuntimeSlot::Consuming ||
            s.generation != pa.generation ||
            !s.activeReaders.erase(pa.readerId))
          return emitError(pa.exitOp->getLoc(),
                           "Empty arrival on non-Consuming ARef slot ")
                 << s.name;
        n.kind = "release";
        n.source = pa.readerId;
        Id rid = appendNode(std::move(n),
                            {-1, -1, now, now, now, now, sequence++, 0, 0},
                            /*alreadyDone=*/true);
        s.lastReleaseNodes.push_back(rid);
        if (auto exit = dyn_cast<GetExitOp>(pa.exitOp);
            exit && exit->getParentOfType<WithOp>().getEngine() == "storer") {
          s.completedStoreGeneration = pa.generation;
          s.completedStoreNode = rid;
        }
        if (--s.emptyPending == 0) {
          s.emptyPending = ch.numConsumers;
          s.emptyPhase ^= 1;
          s.state = RuntimeSlot::Empty;
        }
      }
      pendingArrivals.erase(pendingArrivals.begin() + i);
      progressed = true;
    }
    return success();
  }

  LogicalResult verifyExplicitStagePhase(Operation *op,
                                         const StreamInterpreter &st,
                                         Value stageVal, Value phaseVal,
                                         RingCursor expected) {
    auto evalVal = [&](Value v, int64_t &out) -> LogicalResult {
      if (auto c = getConstantIntValue(v)) {
        out = *c;
        return success();
      }
      auto it = st.scalars.find(v);
      if (it == st.scalars.end())
        return op->emitOpError("unknown stage/phase operand in ARef simulator");
      out = it->second;
      return success();
    };
    if (stageVal) {
      int64_t gotStage = 0;
      if (failed(evalVal(stageVal, gotStage)))
        return failure();
      if (gotStage != expected.stage)
        return op->emitOpError("explicit ARef stage ")
               << gotStage << " disagrees with cyclic ring stage "
               << expected.stage;
    }
    if (phaseVal) {
      int64_t gotPhase = 0;
      if (failed(evalVal(phaseVal, gotPhase)))
        return failure();
      if (gotPhase != expected.phase)
        return op->emitOpError("explicit ARef phase ")
               << gotPhase << " disagrees with cyclic ring phase "
               << expected.phase;
    }
    return success();
  }

  LogicalResult stepZeroCost(StreamInterpreter &st, const Resource &resCfg,
                             bool allowGates, bool &progressed,
                             bool &atHardwareTask) {
    atHardwareTask = false;
    while (!st.finished()) {
      Frame &f = st.stack.back();
      if (f.it == f.block->end()) {
        st.stack.pop_back();
        progressed = true;
        continue;
      }
      Operation *op = &*f.it;

      if (isHardwareWorkOp(op, st)) {
        atHardwareTask = true;
        st.waitReason.clear();
        return success();
      }

      if (auto copy = dyn_cast<memref::CopyOp>(op)) {
        // Internal zero-latency SPM->ACC copy on `@rvm`.
        if (failed(executeInternalMatrixSeed(st, copy)))
          return failure();
        ++f.it;
        progressed = true;
        continue;
      }

      if (auto yield = dyn_cast<scf::YieldOp>(op)) {
        if (f.kind == Frame::LoopBody) {
          scf::ForOp loop = f.loopOp;
          SmallVector<Id> nextTokens;
          SmallVector<int64_t> nextScalars;
          for (Value v : yield.getOperands()) {
            if (isa<buddy::aref::TokenType>(v.getType()))
              nextTokens.push_back(st.tokens.lookup(v));
            else
              nextScalars.push_back(st.scalars.lookup(v));
          }
          int64_t nextIv = f.iv + f.step;
          bool keepGoing = f.unsignedCmp ? (static_cast<uint64_t>(nextIv) <
                                            static_cast<uint64_t>(f.ub))
                                         : (nextIv < f.ub);
          if (keepGoing) {
            f.iv = nextIv;
            st.scalars[loop.getInductionVar()] = nextIv;
            unsigned tIdx = 0, sIdx = 0;
            for (BlockArgument arg : loop.getRegionIterArgs()) {
              if (isa<buddy::aref::TokenType>(arg.getType()))
                st.tokens[arg] = nextTokens[tIdx++];
              else
                st.scalars[arg] = nextScalars[sIdx++];
            }
            f.it = loop.getBody()->begin();
          } else {
            unsigned tIdx = 0, sIdx = 0;
            for (Value res : loop.getResults()) {
              if (isa<buddy::aref::TokenType>(res.getType()))
                st.tokens[res] = nextTokens[tIdx++];
              else
                st.scalars[res] = nextScalars[sIdx++];
            }
            st.stack.pop_back();
          }
          progressed = true;
          continue;
        }
        if (f.kind == Frame::IfBranch) {
          scf::IfOp ifOp = f.ifOp;
          for (auto [res, val] :
               llvm::zip(ifOp.getResults(), yield.getOperands())) {
            if (isa<buddy::aref::TokenType>(res.getType()))
              st.tokens[res] = st.tokens.lookup(val);
            else if (st.views.count(val))
              st.views[res] = st.views[val];
            else
              st.scalars[res] = st.scalars.lookup(val);
          }
          st.stack.pop_back();
          progressed = true;
          continue;
        }
        return op->emitError("unexpected scf.yield in ARef stream");
      }

      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        auto evalIdx = [&](Value v, int64_t &out) -> LogicalResult {
          if (auto c = getConstantIntValue(v)) {
            out = *c;
            return success();
          }
          if (!st.scalars.count(v))
            return loop.emitOpError("unknown loop bound in ARef simulator");
          out = st.scalars[v];
          return success();
        };
        int64_t lb = 0, ub = 0, step = 1;
        if (failed(evalIdx(loop.getLowerBound(), lb)) ||
            failed(evalIdx(loop.getUpperBound(), ub)) ||
            failed(evalIdx(loop.getStep(), step)))
          return failure();
        if (step <= 0)
          return loop.emitOpError("expected positive step in ARef loop");
        bool ucmp = loop.getUnsignedCmp();
        bool hasTrips =
            ucmp ? (static_cast<uint64_t>(lb) < static_cast<uint64_t>(ub))
                 : (lb < ub);
        ++f.it;
        if (!hasTrips) {
          for (auto [res, init] :
               llvm::zip(loop.getResults(), loop.getInitArgs())) {
            if (isa<buddy::aref::TokenType>(res.getType()))
              st.tokens[res] = st.tokens.count(init) ? st.tokens[init] : -1;
            else
              st.scalars[res] = st.scalars.lookup(init);
          }
        } else {
          st.scalars[loop.getInductionVar()] = lb;
          for (auto [arg, init] :
               llvm::zip(loop.getRegionIterArgs(), loop.getInitArgs())) {
            if (isa<buddy::aref::TokenType>(arg.getType()))
              st.tokens[arg] = st.tokens.count(init) ? st.tokens[init] : -1;
            else
              st.scalars[arg] = st.scalars.lookup(init);
          }
          st.stack.push_back(Frame{Frame::LoopBody,
                                   loop.getBody(),
                                   loop.getBody()->begin(),
                                   loop,
                                   lb,
                                   ub,
                                   step,
                                   ucmp,
                                   {}});
        }
        progressed = true;
        continue;
      }

      if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
        int64_t cond = 0;
        if (auto c = getConstantIntValue(ifOp.getCondition()))
          cond = *c;
        else
          cond = st.scalars.lookup(ifOp.getCondition());
        ++f.it;
        if (cond != 0) {
          Block &thenB = ifOp.getThenRegion().front();
          st.stack.push_back(Frame{Frame::IfBranch,
                                   &thenB,
                                   thenB.begin(),
                                   {},
                                   0,
                                   0,
                                   1,
                                   false,
                                   ifOp});
        } else if (!ifOp.getElseRegion().empty()) {
          Block &elseB = ifOp.getElseRegion().front();
          st.stack.push_back(Frame{Frame::IfBranch,
                                   &elseB,
                                   elseB.begin(),
                                   {},
                                   0,
                                   0,
                                   1,
                                   false,
                                   ifOp});
        }
        progressed = true;
        continue;
      }

      if (auto wait = dyn_cast<WaitStoreOp>(op)) {
        if (!allowGates)
          return success();
        Id generation;
        if (auto c = getConstantIntValue(wait.getGeneration()))
          generation = *c;
        else if (auto it = st.scalars.find(wait.getGeneration());
                 it != st.scalars.end())
          generation = it->second;
        else
          return wait.emitOpError("unknown output generation");
        if (generation < 0)
          return wait.emitOpError("expected nonnegative output generation");
        RuntimeChannel &ch = channels[channelMap.lookup(wait.getRef())];
        RuntimeSlot &slot = ch.slots[generation % ch.depth];
        if (slot.completedStoreGeneration < generation) {
          st.waitReason =
              "waiting for store generation " + std::to_string(generation);
          return success();
        }
        Node node;
        node.kind = "wait_store";
        node.engine = st.engine;
        node.source = ch.id;
        node.buffer = slot.name;
        node.slot = generation % ch.depth;
        node.generation = generation;
        node.work = wait.getWindow();
        node.pc = st.pcCounter++;
        node.deps.push_back(slot.completedStoreNode);
        if (st.controlDependency >= 0)
          node.deps.push_back(st.controlDependency);
        st.controlDependency = appendNode(
            std::move(node),
            {st.issuer, -1, now, now, now, now, sequence++, 0, 0}, true);
        ++f.it;
        st.waitReason.clear();
        progressed = true;
        continue;
      }

      if (auto bufOp = dyn_cast<BufferOp>(op)) {
        auto it = st.tokens.find(bufOp.getToken());
        if (it == st.tokens.end() || it->second < 0 ||
            !tokenRecords[it->second].active)
          return bufOp.emitOpError("aref.buffer uses an inactive ARef token");
        TokenRecord &tr = tokenRecords[it->second];
        if (failed(verifyExplicitStagePhase(bufOp, st, bufOp.getStage(),
                                            Value(), {tr.stage, 0})))
          return failure();
        const RuntimeChannel &ch = channels[tr.channelId];
        for (auto [bIdx, resBuf] : llvm::enumerate(bufOp.getBuffers()))
          st.views[resBuf] = makeSlotView(ch, tr.stage, bIdx);
        ++f.it;
        progressed = true;
        continue;
      }

      if (isa<PutExitOp, GetExitOp>(op)) {
        bool isPut = isa<PutExitOp>(op);
        Value tokVal = isPut ? cast<PutExitOp>(op).getToken()
                             : cast<GetExitOp>(op).getToken();
        Value stageVal = isPut ? cast<PutExitOp>(op).getStage()
                               : cast<GetExitOp>(op).getStage();
        auto it = st.tokens.find(tokVal);
        if (it == st.tokens.end() || it->second < 0 ||
            !tokenRecords[it->second].active)
          return op->emitOpError("unmatched or already exited ARef token");
        TokenRecord &tr = tokenRecords[it->second];
        if (tr.isPut != isPut)
          return op->emitOpError("mismatched put/get ARef exit");
        if (failed(verifyExplicitStagePhase(op, st, stageVal, Value(),
                                            {tr.stage, 0})))
          return failure();

        PendingArrival pa;
        pa.kind = isPut ? PendingArrival::Publish : PendingArrival::Release;
        pa.exitOp = op;
        pa.channelId = tr.channelId;
        pa.stage = tr.stage;
        pa.generation = tr.generation;
        pa.readerId = tr.readerId;
        pa.enterNodeId = tr.enterNodeId;
        pa.waitTasks = tr.taskUses;
        pa.extraDeps = tr.seedDeps;
        if (!tr.taskUses.empty()) {
          const Node &lastUse = graph.nodes[tr.taskUses.back()];
          pa.m = lastUse.m;
          pa.n = lastUse.n;
          pa.panel = lastUse.panel;
          if (tr.enterNodeId >= 0) {
            Node &en = graph.nodes[tr.enterNodeId];
            if (en.m < 0) {
              en.m = lastUse.m;
              en.n = lastUse.n;
              en.panel = lastUse.panel;
            }
          }
        } else {
          const RuntimeSlot &s = channels[tr.channelId].slots[tr.stage];
          pa.m = s.tileM;
          pa.n = s.tileN;
        }
        tr.active = false;
        pendingArrivals.push_back(std::move(pa));
        ++f.it;
        ++st.pcCounter;
        progressed = true;
        if (failed(fireReadyArrivals(progressed)))
          return failure();
        continue;
      }

      if (auto put = dyn_cast<PutEnterOp>(op)) {
        if (!allowGates)
          return success();
        if (!st.capacity(resCfg)) {
          st.waitReason = "issuer FIFO or inflight limit full before put.enter";
          return success();
        }
        Id cid = channelMap.lookup(put.getRef());
        RuntimeChannel &ch = channels[cid];
        RingCursor nextCur = st.putCursors[cid].next(ch.depth);
        if (failed(verifyExplicitStagePhase(put, st, put.getStage(),
                                            put.getPhase(), nextCur)))
          return failure();

        RuntimeSlot &s = ch.slots[nextCur.stage];
        if (s.emptyPhase != nextCur.phase || s.state != RuntimeSlot::Empty) {
          st.waitReason = "waiting for " + s.name + " Empty phase " +
                          std::to_string(nextCur.phase);
          return success();
        }

        st.putCursors[cid] = nextCur;
        Id gen = ch.nextGeneration++;
        s.state = RuntimeSlot::Producing;
        s.generation = gen;
        s.expected = ch.numConsumers;
        s.remaining = ch.numConsumers;
        s.activeReaders.clear();
        for (auto &reg : s.publishedRegions)
          reg.clear();
        s.tileM = -1;
        s.tileN = -1;
        s.unlocatedTasks.clear();
        s.writerActive = true;

        Node n;
        n.kind = "reserve";
        n.engine = st.engine;
        n.pc = st.pcCounter++;
        n.source = cid;
        n.buffer = s.name;
        n.slot = nextCur.stage;
        n.generation = gen;
        n.readers = ch.numConsumers;
        n.deps = s.lastReleaseNodes;
        if (st.controlDependency >= 0)
          n.deps.push_back(st.controlDependency);
        s.lastReleaseNodes.clear();
        Id nid = appendNode(
            std::move(n), {st.issuer, -1, now, now, now, now, sequence++, 0, 0},
            /*alreadyDone=*/true);

        Id tidRec = static_cast<Id>(tokenRecords.size());
        tokenRecords.push_back(
            {tidRec, true, cid, nextCur.stage, gen, -1, nid, true, {}, {}});
        st.tokens[put.getToken()] = tidRec;
        for (auto [bIdx, resBuf] : llvm::enumerate(put.getBuffers()))
          st.views[resBuf] = makeSlotView(ch, nextCur.stage, bIdx);
        st.waitReason.clear();
        ++f.it;
        progressed = true;
        continue;
      }

      if (auto get = dyn_cast<GetEnterOp>(op)) {
        if (!allowGates)
          return success();
        if (!st.capacity(resCfg)) {
          st.waitReason = "issuer FIFO or inflight limit full before get.enter";
          return success();
        }
        Id cid = channelMap.lookup(get.getRef());
        RuntimeChannel &ch = channels[cid];
        RingCursor nextCur = st.getCursors[cid].next(ch.depth);
        if (failed(verifyExplicitStagePhase(get, st, get.getStage(),
                                            get.getPhase(), nextCur)))
          return failure();

        RuntimeSlot &s = ch.slots[nextCur.stage];
        if (s.fullPhase != nextCur.phase ||
            (s.state != RuntimeSlot::Full &&
             s.state != RuntimeSlot::Consuming)) {
          st.waitReason = "waiting for " + s.name + " Full phase " +
                          std::to_string(nextCur.phase);
          return success();
        }
        if (s.remaining <= 0)
          return get.emitOpError("too many consumers for ARef slot ") << s.name;

        st.getCursors[cid] = nextCur;
        --s.remaining;
        Id readerId = nextReaderId++;
        s.activeReaders.insert(readerId);
        s.state = RuntimeSlot::Consuming;

        Node n;
        n.kind = "acquire";
        n.engine = st.engine;
        n.pc = st.pcCounter++;
        n.source = readerId;
        n.buffer = s.name;
        n.slot = nextCur.stage;
        n.generation = s.generation;
        n.readers = s.expected;
        if (s.lastPublishNode >= 0)
          n.deps.push_back(s.lastPublishNode);
        if (st.controlDependency >= 0)
          n.deps.push_back(st.controlDependency);
        Id nid = appendNode(
            std::move(n), {st.issuer, -1, now, now, now, now, sequence++, 0, 0},
            /*alreadyDone=*/true);

        Id tidRec = static_cast<Id>(tokenRecords.size());
        tokenRecords.push_back({tidRec,
                                false,
                                cid,
                                nextCur.stage,
                                s.generation,
                                readerId,
                                nid,
                                true,
                                {},
                                {}});
        st.tokens[get.getToken()] = tidRec;
        for (auto [bIdx, resBuf] : llvm::enumerate(get.getBuffers()))
          st.views[resBuf] = makeSlotView(ch, nextCur.stage, bIdx);
        st.waitReason.clear();
        ++f.it;
        progressed = true;
        continue;
      }

      if (failed(evalPureOp(op, st.scalars, st.views)))
        return failure();
      ++f.it;
      progressed = true;
    }
    st.waitReason.clear();
    return success();
  }

  LogicalResult retireAndPump() {
    while (!events.empty() && events.top().first == now) {
      Id tid = events.top().second;
      events.pop();
      const Node &n = graph.nodes[tid];
      EngineState &eng = engines.at(n.resource);
      --eng.issuers[schedule.placements[tid].issuer].inflight;
      if (tensors)
        commitFunctionalTask(tid);
      taskCompleted[tid] = true;
    }

    for (;;) {
      bool progressed = false;
      if (failed(fireReadyArrivals(progressed)))
        return failure();
      for (auto &[resName, eng] : engines) {
        for (StreamInterpreter &st : eng.issuers) {
          bool atHw = false;
          if (failed(stepZeroCost(st, eng.r, /*allowGates=*/false, progressed,
                                  atHw)))
            return failure();
        }
      }
      if (!progressed)
        break;
    }
    return success();
  }

  LogicalResult classifyAndCreateTask(StreamInterpreter &st, Operation *op,
                                      Id &outTaskId) {
    Node n;
    n.resource = st.resource;
    n.engine = st.engine;
    n.pc = st.pcCounter++;
    if (st.controlDependency >= 0)
      n.deps.push_back(st.controlDependency);

    DenseMap<Value, RuntimeView> localViews;
    DenseMap<Value, int64_t> localScalars;
    SmallVector<std::pair<RuntimeView, bool>> taskAccesses;

    if (auto copy = dyn_cast<memref::CopyOp>(op)) {
      auto sIt = st.views.find(copy.getSource());
      auto dIt = st.views.find(copy.getTarget());
      if (sIt == st.views.end() || dIt == st.views.end())
        return copy.emitOpError("unknown memref operand in ARef copy");
      const RuntimeView &src = sIt->second;
      const RuntimeView &dst = dIt->second;
      if (src.sizes != dst.sizes || src.elementBytes != dst.elementBytes)
        return copy.emitOpError("runtime slice shape mismatch in ARef copy");
      localViews[copy.getSource()] = src;
      localViews[copy.getTarget()] = dst;
      taskAccesses.push_back({src, false});
      taskAccesses.push_back({dst, true});

      int64_t elems = 1;
      for (int64_t s : dst.sizes)
        if (llvm::MulOverflow(elems, s, elems))
          return copy.emitOpError("ARef copy work overflow");
      if (llvm::MulOverflow(elems, static_cast<int64_t>(dst.elementBytes),
                            n.work))
        return copy.emitOpError("ARef copy byte work overflow");

      const BackingStorage &srcB = backings[src.backingId];
      const BackingStorage &dstB = backings[dst.backingId];
      n.kind = "copy";
      if (looksLikeGemm) {
        if (srcB.argIndex == 0 && src.sizes.size() == 2) {
          n.kind = "load_a";
          n.m = src.rootOffsets[0] / logicalTm;
          n.k = src.rootOffsets[1];
          n.rows = src.sizes[0];
          n.width = src.sizes[1];
        } else if (srcB.argIndex == 1 && src.sizes.size() == 2) {
          n.kind = "load_b";
          n.k = src.rootOffsets[0];
          n.n = src.rootOffsets[1] / logicalTn;
          n.width = src.sizes[0];
          n.cols = src.sizes[1];
        } else if (srcB.argIndex == 2 && dstB.channelId >= 0 &&
                   src.sizes.size() == 2) {
          n.kind = "load_c";
          n.m = src.rootOffsets[0] / logicalTm;
          n.n = src.rootOffsets[1] / logicalTn;
          n.rows = src.sizes[0];
          n.cols = src.sizes[1];
          RuntimeSlot &cSlot = channels[dstB.channelId].slots[dstB.slotIndex];
          cSlot.tileM = n.m;
          cSlot.tileN = n.n;
        } else if (dstB.argIndex ==
                       static_cast<int64_t>(fn.getNumArguments()) - 1 &&
                   dst.sizes.size() == 2) {
          n.kind = "store";
          n.m = dst.rootOffsets[0] / logicalTm;
          n.n = dst.rootOffsets[1] / logicalTn;
          n.rows = dst.sizes[0];
          n.cols = dst.sizes[1];
          if (srcB.channelId >= 0) {
            RuntimeSlot &outSlot =
                channels[srcB.channelId].slots[srcB.slotIndex];
            n.buffer = outSlot.name;
            n.slot = srcB.slotIndex;
            n.generation = outSlot.generation;
            outSlot.tileM = n.m;
            outSlot.tileN = n.n;
            for (Id uid : outSlot.unlocatedTasks) {
              graph.nodes[uid].m = n.m;
              graph.nodes[uid].n = n.n;
            }
            outSlot.unlocatedTasks.clear();
          }
        }
      }
    } else if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
      for (Value operand : op->getOperands()) {
        if (isa<BaseMemRefType>(operand.getType())) {
          if (!st.views.count(operand))
            return op->emitOpError("unknown memref in ARef Linalg op");
          localViews[operand] = st.views[operand];
        } else if (st.scalars.count(operand)) {
          localScalars[operand] = st.scalars[operand];
        }
      }
      op->walk([&](Operation *inner) {
        for (Value operand : inner->getOperands()) {
          if (st.scalars.count(operand))
            localScalars[operand] = st.scalars[operand];
        }
      });
      for (Value in : linalgOp.getDpsInputs())
        if (isa<BaseMemRefType>(in.getType()))
          taskAccesses.push_back({localViews.at(in), false});
      for (Value out : linalgOp.getDpsInits())
        if (isa<BaseMemRefType>(out.getType()))
          taskAccesses.push_back({localViews.at(out), true});

      if (auto dot = dyn_cast<linalg::MatmulOp>(op)) {
        const RuntimeView &va = localViews[dot.getInputs()[0]];
        const RuntimeView &vb = localViews[dot.getInputs()[1]];
        const RuntimeView &vc = localViews[dot.getOutputs()[0]];
        if (va.sizes.size() != 2 || vb.sizes.size() != 2 ||
            vc.sizes.size() != 2 || va.sizes[0] != vc.sizes[0] ||
            va.sizes[1] != vb.sizes[0] || vb.sizes[1] != vc.sizes[1])
          return dot.emitOpError("incompatible runtime matmul dimensions");
        n.kind = "matmul";
        n.rows = vc.sizes[0];
        n.cols = vc.sizes[1];
        n.width = va.sizes[1];
        if (llvm::MulOverflow(n.rows, n.cols, n.work) ||
            llvm::MulOverflow(n.work, n.width, n.work))
          return dot.emitOpError("ARef matrix work overflow");
        const BackingStorage &ba = backings[va.backingId];
        const BackingStorage &bb = backings[vb.backingId];
        if (ba.channelId >= 0) {
          const RuntimeSlot &sa = channels[ba.channelId].slots[ba.slotIndex];
          n.inputA = sa.lastProducerTasks[ba.bufferIndex];
          if (n.inputA >= 0) {
            n.m = graph.nodes[n.inputA].m;
            n.k = graph.nodes[n.inputA].k;
            n.panel = graph.nodes[n.inputA].panel;
          }
        }
        if (bb.channelId >= 0) {
          const RuntimeSlot &sb = channels[bb.channelId].slots[bb.slotIndex];
          n.inputB = sb.lastProducerTasks[bb.bufferIndex];
          if (n.inputB >= 0) {
            n.n = graph.nodes[n.inputB].n;
            if (n.k == 0)
              n.k = graph.nodes[n.inputB].k;
            if (n.panel < 0)
              n.panel = graph.nodes[n.inputB].panel;
          }
        }
        const BackingStorage &bc = backings[vc.backingId];
        if (bc.channelId >= 0 && n.m >= 0 && n.n >= 0) {
          RuntimeSlot &sc = channels[bc.channelId].slots[bc.slotIndex];
          sc.tileM = n.m;
          sc.tileN = n.n;
          for (Id uid : sc.unlocatedTasks) {
            graph.nodes[uid].m = n.m;
            graph.nodes[uid].n = n.n;
          }
          sc.unlocatedTasks.clear();
        }
      } else if (auto fill = dyn_cast<linalg::FillOp>(op)) {
        const RuntimeView &vc = localViews[fill.getOutputs()[0]];
        n.kind = looksLikeGemm ? "zero" : "fill";
        n.rows = vc.sizes.size() >= 1 ? vc.sizes[0] : 1;
        n.cols = vc.sizes.size() >= 2 ? vc.sizes[1] : 1;
        const BackingStorage &bc = backings[vc.backingId];
        if (bc.channelId >= 0) {
          const RuntimeSlot &sc = channels[bc.channelId].slots[bc.slotIndex];
          if (sc.tileM >= 0) {
            n.m = sc.tileM;
            n.n = sc.tileN;
          }
        }
        int64_t elems = 1;
        for (int64_t s : vc.sizes)
          if (llvm::MulOverflow(elems, s, elems))
            return fill.emitOpError("ARef fill work overflow");
        n.work = elems * (looksLikeGemm ? 4 : 1);
      } else {
        Value outBuf = linalgOp.getDpsInits().front();
        const RuntimeView &vc = localViews[outBuf];
        n.kind = looksLikeGemm ? "relu" : "generic";
        n.rows = vc.sizes.size() >= 1 ? vc.sizes[0] : 1;
        n.cols = vc.sizes.size() >= 2 ? vc.sizes[1] : 1;
        SmallVector<Id, 2> unlocatedInputs;
        for (const auto &[v, isWrite] : taskAccesses) {
          const BackingStorage &bs = backings[v.backingId];
          if (!isWrite && bs.channelId >= 0) {
            const RuntimeSlot &sc = channels[bs.channelId].slots[bs.slotIndex];
            if (looksLikeGemm)
              llvm::append_range(unlocatedInputs, sc.unlocatedTasks);
            if (sc.tileM >= 0) {
              n.m = sc.tileM;
              n.n = sc.tileN;
            }
          }
        }
        const BackingStorage &bc = backings[vc.backingId];
        if (bc.channelId >= 0) {
          RuntimeSlot &outSlot = channels[bc.channelId].slots[bc.slotIndex];
          // A zero-K seed has no operand loads from which to infer its tile.
          // Carry its node IDs through ReLU so the eventual DDR store can
          // locate both operations, even after ACC advances to a new tile.
          llvm::append_range(outSlot.unlocatedTasks, unlocatedInputs);
          if (n.m >= 0 && n.n >= 0) {
            outSlot.tileM = n.m;
            outSlot.tileN = n.n;
          }
        }
        int64_t elems = 1;
        for (int64_t s : vc.sizes)
          if (llvm::MulOverflow(elems, s, elems))
            return op->emitOpError("ARef generic work overflow");
        n.work = elems;
      }
    }

    if (auto pAttr = op->getAttrOfType<IntegerAttr>("aref.panel");
        pAttr && n.panel < 0)
      n.panel = pAttr.getInt();
    if (auto mAttr = op->getAttrOfType<IntegerAttr>("aref.m"); mAttr && n.m < 0)
      n.m = mAttr.getInt();
    if (auto nAttr = op->getAttrOfType<IntegerAttr>("aref.n"); nAttr && n.n < 0)
      n.n = nAttr.getInt();
    if (looksLikeGemm) {
      if (n.kind != "zero" && n.kind != "relu") {
        if (n.m < 0 && fullM > 0)
          n.m = 0;
        if (n.n < 0 && fullN > 0)
          n.n = 0;
      }
      if (n.m >= 0 && n.rows == 0 && fullM > 0)
        n.rows = std::min(logicalTm, fullM - n.m * logicalTm);
      if (n.n >= 0 && n.cols == 0 && fullN > 0)
        n.cols = std::min(logicalTn, fullN - n.n * logicalTn);
      if (n.kind == "load_a" || n.kind == "load_b") {
        // Structured GEMM visits the same ordered K slices for every tile.
        // A load lacks the N coordinate and B lacks M, so counting loads
        // across tiles overcounts panels. Reuse the ordinal of each logical
        // K offset, including when the last panel is narrower.
        if (n.panel < 0)
          n.panel = panelByK.try_emplace(n.k, panelByK.size()).first->second;
        else
          panelByK[n.k] = n.panel;
      }
    }

    // Bind active ARef regions and intra-stream memory scoreboard dependencies.
    SmallVector<TokenRecord *, 4> usedTokens;
    for (const auto &[v, isWrite] : taskAccesses) {
      const BackingStorage &bs = backings[v.backingId];
      if (bs.channelId >= 0) {
        TokenRecord *tr = findActiveTokenForBacking(st, v.backingId);
        if (!tr)
          return op->emitOpError("tile access without a live ARef region");
        if (tr->enterNodeId >= 0)
          n.deps.push_back(tr->enterNodeId);
        llvm::append_range(n.deps, tr->seedDeps);
        if (!llvm::is_contained(usedTokens, tr))
          usedTokens.push_back(tr);
      }

      auto &writes = st.recentWrites[v.backingId];
      for (const TrackedAccess &prev : writes) {
        if (!viewsDisjointOnSameBacking(v, prev.view))
          n.deps.push_back(prev.tid);
      }
      if (isWrite) {
        auto &reads = st.recentReads[v.backingId];
        for (const TrackedAccess &prev : reads) {
          if (!viewsDisjointOnSameBacking(v, prev.view))
            n.deps.push_back(prev.tid);
        }
      }
    }

    Placement p;
    p.issuer = st.issuer;
    p.dispatch = now;
    p.fifoDepth = static_cast<Id>(st.fifo.size()) + 1;
    p.inflight = st.inflight + 1;

    bool deferCoordBackfill = looksLikeGemm &&
                              (n.kind == "zero" || n.kind == "relu") &&
                              (n.m < 0 || n.n < 0);
    Id tid = appendNode(std::move(n), p, /*alreadyDone=*/false);
    if (deferCoordBackfill) {
      for (TokenRecord *tr : usedTokens) {
        if (tr->isPut)
          channels[tr->channelId].slots[tr->stage].unlocatedTasks.push_back(
              tid);
      }
    }

    // Update intra-stream scoreboard and check cross-stream hazards.
    for (const auto &[v, isWrite] : taskAccesses) {
      if (isWrite) {
        auto &writes = st.recentWrites[v.backingId];
        writes.erase(std::remove_if(writes.begin(), writes.end(),
                                    [&](const TrackedAccess &prev) {
                                      return viewContainedIn(prev.view, v);
                                    }),
                     writes.end());
        writes.push_back({tid, v});
        auto &reads = st.recentReads[v.backingId];
        reads.erase(std::remove_if(reads.begin(), reads.end(),
                                   [&](const TrackedAccess &prev) {
                                     return viewContainedIn(prev.view, v);
                                   }),
                    reads.end());
      } else {
        st.recentReads[v.backingId].push_back({tid, v});
      }

      const BackingStorage &bs = backings[v.backingId];
      if (bs.channelId >= 0) {
        RuntimeSlot &s = channels[bs.channelId].slots[bs.slotIndex];
        if (isWrite) {
          s.publishedRegions[bs.bufferIndex].push_back(v);
          s.lastProducerTasks[bs.bufferIndex] = tid;
        } else if (!llvm::any_of(s.publishedRegions[bs.bufferIndex],
                                 [&](const RuntimeView &w) {
                                   return viewContainedIn(v, w);
                                 })) {
          return op->emitOpError("reader uses an unpublished tile view");
        }
      } else if (timingIndependent && (isWrite || bs.mayHaveWriteConflict)) {
        if (!llvm::is_contained(v.sizes, int64_t(0))) {
          auto checkAgainst =
              [&](const UnmanagedAccess &prev) -> LogicalResult {
            if (prev.tid == tid || (!isWrite && !prev.write))
              return success();
            if (llvm::is_contained(prev.view.sizes, int64_t(0)))
              return success();
            const BackingStorage &pbs = backings[prev.view.backingId];
            bool disjoint = false;
            if (v.backingId != prev.view.backingId) {
              if (bs.argIndex < 0 || pbs.argIndex < 0 || argsDisjoint ||
                  bs.noAlias || pbs.noAlias)
                disjoint = true;
            } else {
              disjoint = viewsDisjointOnSameBacking(v, prev.view);
            }
            if (!disjoint && !happensBefore(prev.tid, tid))
              return op->emitOpError(
                  "missing completion dependency on a conflicting tile access");
            return success();
          };

          bool canUseGrid = v.unitStepFromRoot && !v.transposedRoot &&
                            v.sizes.size() == 2 &&
                            (bs.argIndex < 0 || argsDisjoint || bs.noAlias);
          for (const UnmanagedAccess &prev : fallbackUnmanaged) {
            if (failed(checkAgainst(prev)))
              return failure();
          }
          if (canUseGrid) {
            int64_t r0c = v.rootOffsets[0] / 32;
            int64_t r1c = (v.rootOffsets[0] + v.sizes[0] - 1) / 32;
            int64_t c0c = v.rootOffsets[1] / 32;
            int64_t c1c = (v.rootOffsets[1] + v.sizes[1] - 1) / 32;
            for (int64_t rc = r0c; rc <= r1c; ++rc) {
              for (int64_t cc = c0c; cc <= c1c; ++cc) {
                auto gIt = gridUnmanaged.find({v.backingId, rc, cc});
                if (gIt != gridUnmanaged.end()) {
                  for (const UnmanagedAccess &prev : gIt->second)
                    if (failed(checkAgainst(prev)))
                      return failure();
                }
              }
            }
            for (int64_t rc = r0c; rc <= r1c; ++rc)
              for (int64_t cc = c0c; cc <= c1c; ++cc)
                gridUnmanaged[{v.backingId, rc, cc}].push_back(
                    {tid, v, isWrite});
          } else {
            for (const auto &[key, bucket] : gridUnmanaged) {
              if (std::get<0>(key) == v.backingId ||
                  (!argsDisjoint && bs.argIndex >= 0 && !bs.noAlias)) {
                for (const UnmanagedAccess &prev : bucket)
                  if (failed(checkAgainst(prev)))
                    return failure();
              }
            }
            fallbackUnmanaged.push_back({tid, v, isWrite});
          }
        }
      }
    }

    for (TokenRecord *tr : usedTokens)
      tr->taskUses.push_back(tid);

    taskOps[tid] = op;
    taskViews[tid] = std::move(localViews);
    taskScalars[tid] = std::move(localScalars);
    outTaskId = tid;
    return success();
  }

  LogicalResult dispatchEngine(EngineState &eng) {
    for (StreamInterpreter &st : eng.issuers) {
      Id admitted = 0;
      while (admitted < eng.r.issueWidth && !st.finished()) {
        bool progressed = false;
        bool atHw = false;
        if (failed(
                stepZeroCost(st, eng.r, /*allowGates=*/true, progressed, atHw)))
          return failure();
        if (!atHw)
          break;
        if (!st.capacity(eng.r)) {
          st.waitReason = st.inflight == eng.r.maxInflight
                              ? "issuer inflight limit reached"
                              : "issuer FIFO full";
          break;
        }
        Frame &f = st.stack.back();
        Operation *hwOp = &*f.it;
        Id tid = -1;
        if (failed(classifyAndCreateTask(st, hwOp, tid)))
          return failure();
        st.fifo.push_back(tid);
        ++st.inflight;
        ++admitted;
        ++f.it;
        bool postProg = false, postHw = false;
        if (failed(stepZeroCost(st, eng.r, /*allowGates=*/false, postProg,
                                postHw)))
          return failure();
      }
    }
    return success();
  }

  LogicalResult issueEngineHeads(const std::string & /*resName*/,
                                 EngineState &eng) {
    std::vector<Id> issuedCount(eng.issuers.size(), 0);
    for (;;) {
      auto unitIt =
          std::min_element(eng.unitAvailable.begin(), eng.unitAvailable.end());
      if (unitIt == eng.unitAvailable.end() || *unitIt > now)
        break;
      Id chosenIssuer = -1;
      Tick bestDispatch = kNever;
      for (Id idx = 0; idx < static_cast<Id>(eng.issuers.size()); ++idx) {
        StreamInterpreter &st = eng.issuers[idx];
        if (issuedCount[idx] >= eng.r.issueWidth || st.fifo.empty())
          continue;
        Id head = st.fifo.front();
        bool ready = llvm::all_of(graph.nodes[head].deps,
                                  [&](Id d) { return isTaskDone(d); });
        if (!ready)
          continue;
        Tick disp = schedule.placements[head].dispatch;
        if (disp < bestDispatch) {
          bestDispatch = disp;
          chosenIssuer = idx;
        }
      }
      if (chosenIssuer < 0)
        break;

      StreamInterpreter &st = eng.issuers[chosenIssuer];
      Id tid = st.fifo.front();
      st.fifo.erase(st.fifo.begin());
      ++issuedCount[chosenIssuer];

      const Node &n = graph.nodes[tid];
      Tick duration = timingIndependent
                          ? 0
                          : (eng.r.rate ? ceilDiv(n.work, eng.r.rate) : 0);
      Tick baseLat = timingIndependent ? 1 : eng.r.latency;
      Tick baseII = timingIndependent ? 1 : eng.r.initiationInterval;
      if (duration >= kNever - baseLat)
        return program.emitOpError("ARef task latency overflow");
      Tick lat = baseLat + duration;
      Tick interval = std::max(duration, baseII);
      if (std::max(lat, interval) >= kNever - now)
        return program.emitOpError("ARef simulation time overflow");

      Id unitIdx = static_cast<Id>(unitIt - eng.unitAvailable.begin());
      *unitIt = now + interval;

      Placement &p = schedule.placements[tid];
      p.unit = unitIdx;
      p.issue = p.start = now;
      p.end = now + lat;
      p.sequence = sequence++;

      eng.busy +=
          std::max<Tick>(0, p.end - std::max(eng.unitEnd[unitIdx], p.start));
      eng.unitEnd[unitIdx] = std::max(eng.unitEnd[unitIdx], p.end);

      if (tensors && failed(stageFunctionalTask(tid)))
        return failure();

      events.emplace(p.end, tid);
    }
    return success();
  }

  LogicalResult stageFunctionalTask(Id tid) {
    Operation *op = taskOps[tid];
    const auto &views = taskViews[tid];
    const auto &scalars = taskScalars[tid];
    InFlightFunctional state;

    auto forEachElemOffset = [&](const RuntimeView &v,
                                 auto &&fnOff) -> LogicalResult {
      int64_t total = 1;
      for (int64_t s : v.sizes)
        total *= s;
      if (total == 0)
        return success();
      std::vector<int64_t> idx(v.sizes.size(), 0);
      for (int64_t linear = 0; linear < total; ++linear) {
        int64_t rem = linear;
        for (int d = static_cast<int>(v.sizes.size()) - 1; d >= 0; --d) {
          idx[d] = v.sizes[d] ? rem % v.sizes[d] : 0;
          rem = v.sizes[d] ? rem / v.sizes[d] : 0;
        }
        int64_t off = v.offset;
        for (size_t d = 0; d < idx.size(); ++d)
          off += idx[d] * v.strides[d];
        if (failed(fnOff(off)))
          return failure();
      }
      return success();
    };

    auto lockViewRead = [&](const RuntimeView &v) -> LogicalResult {
      BackingStorage &bs = backings[v.backingId];
      return forEachElemOffset(v, [&](int64_t off) -> LogicalResult {
        auto wIt = bs.elemWrites.find(off);
        if (wIt != bs.elemWrites.end() && wIt->second > 0)
          return op->emitOpError("runtime data race: reading element while an "
                                 "asynchronous write is in flight");
        ++bs.elemReads[off];
        state.readElems.emplace_back(v.backingId, off);
        return success();
      });
    };
    auto lockViewWrite = [&](const RuntimeView &v) -> LogicalResult {
      BackingStorage &bs = backings[v.backingId];
      return forEachElemOffset(v, [&](int64_t off) -> LogicalResult {
        auto wIt = bs.elemWrites.find(off);
        auto rIt = bs.elemReads.find(off);
        if ((wIt != bs.elemWrites.end() && wIt->second > 0) ||
            (rIt != bs.elemReads.end() && rIt->second > 0))
          return op->emitOpError("runtime data race: writing element while "
                                 "another asynchronous access is in flight");
        ++bs.elemWrites[off];
        state.writeElems.emplace_back(v.backingId, off);
        return success();
      });
    };

    auto elemPtr = [&](const RuntimeView &v,
                       ArrayRef<int64_t> coords) -> const uint8_t * {
      int64_t off = v.offset;
      for (size_t d = 0; d < coords.size(); ++d)
        off += coords[d] * v.strides[d];
      return backings[v.backingId].data() +
             static_cast<size_t>(off) * v.elementBytes;
    };

    if (auto copy = dyn_cast<memref::CopyOp>(op)) {
      const RuntimeView &src = views.at(copy.getSource());
      const RuntimeView &dst = views.at(copy.getTarget());
      if (failed(lockViewRead(src)) || failed(lockViewWrite(dst)))
        return failure();

      int64_t total = 1;
      for (int64_t s : src.sizes)
        total *= s;
      StagedWrite sw;
      sw.target = dst;
      sw.data.resize(static_cast<size_t>(total) * src.elementBytes);
      std::vector<int64_t> idx(src.sizes.size(), 0);
      for (int64_t linear = 0; linear < total; ++linear) {
        int64_t rem = linear;
        for (int d = static_cast<int>(src.sizes.size()) - 1; d >= 0; --d) {
          idx[d] = src.sizes[d] ? rem % src.sizes[d] : 0;
          rem = src.sizes[d] ? rem / src.sizes[d] : 0;
        }
        std::memcpy(sw.data.data() +
                        static_cast<size_t>(linear) * src.elementBytes,
                    elemPtr(src, idx), src.elementBytes);
      }
      state.writes.push_back(std::move(sw));
      inFlightData[tid] = std::move(state);
      return success();
    }

    auto linalgOp = cast<linalg::LinalgOp>(op);
    DenseSet<Value> lockedReadVals, lockedWriteVals;
    for (Value outVal : linalgOp.getDpsInits()) {
      if (lockedWriteVals.insert(outVal).second &&
          failed(lockViewWrite(views.at(outVal))))
        return failure();
    }
    for (Value inVal : linalgOp.getDpsInputs()) {
      if (!isa<BaseMemRefType>(inVal.getType()))
        continue;
      if (!lockedWriteVals.contains(inVal) &&
          lockedReadVals.insert(inVal).second &&
          failed(lockViewRead(views.at(inVal))))
        return failure();
    }

    auto loadView = [&](Value val) -> std::vector<uint8_t> {
      const RuntimeView &v = views.at(val);
      int64_t total = 1;
      for (int64_t s : v.sizes)
        total *= s;
      std::vector<uint8_t> buf(static_cast<size_t>(total) * v.elementBytes);
      std::vector<int64_t> idx(v.sizes.size(), 0);
      for (int64_t linear = 0; linear < total; ++linear) {
        int64_t rem = linear;
        for (int d = static_cast<int>(v.sizes.size()) - 1; d >= 0; --d) {
          idx[d] = v.sizes[d] ? rem % v.sizes[d] : 0;
          rem = v.sizes[d] ? rem / v.sizes[d] : 0;
        }
        std::memcpy(buf.data() + static_cast<size_t>(linear) * v.elementBytes,
                    elemPtr(v, idx), v.elementBytes);
      }
      return buf;
    };

    if (auto fill = dyn_cast<linalg::FillOp>(op)) {
      Value scalarIn = fill.getInputs()[0];
      Value outVal = fill.getOutputs()[0];
      const RuntimeView &v = views.at(outVal);
      int64_t fillVal = 0;
      if (auto c = getConstantIntValue(scalarIn))
        fillVal = *c;
      else if (scalars.count(scalarIn))
        fillVal = scalars.lookup(scalarIn);
      int64_t total = 1;
      for (int64_t s : v.sizes)
        total *= s;
      std::vector<uint8_t> buf(static_cast<size_t>(total) * v.elementBytes);
      for (int64_t i = 0; i < total; ++i)
        writeScalarInt(buf.data() + static_cast<size_t>(i) * v.elementBytes,
                       v.elementBytes, fillVal);
      state.writes.push_back(StagedWrite{v, std::move(buf)});
    } else if (auto dot = dyn_cast<linalg::MatmulOp>(op)) {
      Value aVal = dot.getInputs()[0], bVal = dot.getInputs()[1],
            cVal = dot.getOutputs()[0];
      const RuntimeView &va = views.at(aVal), &vb = views.at(bVal),
                        &vc = views.at(cVal);
      std::vector<uint8_t> aBuf = loadView(aVal);
      std::vector<uint8_t> bBuf = loadView(bVal);
      std::vector<uint8_t> cBuf = loadView(cVal);
      bool isSigned = dot.getCast() == linalg::TypeFn::cast_signed;
      int64_t M = vc.sizes[0], N = vc.sizes[1], K = va.sizes[1];
      for (int64_t r = 0; r < M; ++r) {
        for (int64_t c = 0; c < N; ++c) {
          int64_t acc = readScalarInt(
              cBuf.data() + static_cast<size_t>(r * N + c) * vc.elementBytes,
              vc.elementBytes, true);
          for (int64_t k = 0; k < K; ++k) {
            int64_t lhs = readScalarInt(
                aBuf.data() + static_cast<size_t>(r * K + k) * va.elementBytes,
                va.elementBytes, isSigned);
            int64_t rhs = readScalarInt(
                bBuf.data() + static_cast<size_t>(k * N + c) * vb.elementBytes,
                vb.elementBytes, isSigned);
            acc = static_cast<int32_t>(
                static_cast<uint32_t>(acc) +
                static_cast<uint32_t>(static_cast<int32_t>(lhs * rhs)));
          }
          writeScalarInt(cBuf.data() +
                             static_cast<size_t>(r * N + c) * vc.elementBytes,
                         vc.elementBytes, acc);
        }
      }
      state.writes.push_back(StagedWrite{vc, std::move(cBuf)});
    } else if (auto gen = dyn_cast<linalg::GenericOp>(op)) {
      if (gen.getOutputs().size() != 1 ||
          !llvm::all_of(gen.getIteratorTypesArray(), [](utils::IteratorType t) {
            return t == utils::IteratorType::parallel;
          }))
        return gen.emitOpError(
            "functional ARef simulator supports elementwise parallel generics");
      Value outVal = gen.getOutputs()[0];
      const RuntimeView &vo = views.at(outVal);
      int64_t total = 1;
      for (int64_t s : vo.sizes)
        total *= s;
      SmallVector<std::vector<uint8_t>> opBufs;
      SmallVector<unsigned> opBytes;
      for (Value v : gen.getOperands()) {
        if (isa<BaseMemRefType>(v.getType())) {
          opBufs.push_back(loadView(v));
          opBytes.push_back(views.at(v).elementBytes);
        } else {
          opBufs.emplace_back();
          opBytes.push_back(0);
        }
      }
      std::vector<uint8_t> outBuf = loadView(outVal);
      Block &gBody = gen.getRegion().front();
      for (int64_t linear = 0; linear < total; ++linear) {
        DenseMap<Value, int64_t> elemEnv = scalars;
        for (auto [argIdx, bArg] : llvm::enumerate(gBody.getArguments())) {
          Value outer = gen.getOperand(argIdx);
          if (isa<BaseMemRefType>(outer.getType())) {
            elemEnv[bArg] =
                readScalarInt(opBufs[argIdx].data() +
                                  static_cast<size_t>(linear) * opBytes[argIdx],
                              opBytes[argIdx], true);
          } else if (auto c = getConstantIntValue(outer)) {
            elemEnv[bArg] = *c;
          } else {
            elemEnv[bArg] = scalars.lookup(outer);
          }
        }
        DenseMap<Value, RuntimeView> dummyViews;
        for (Operation &sOp : gBody.without_terminator()) {
          if (failed(evalPureOp(&sOp, elemEnv, dummyViews)))
            return failure();
        }
        auto y = cast<linalg::YieldOp>(gBody.getTerminator());
        int64_t res = 0;
        if (auto c = getConstantIntValue(y.getOperand(0)))
          res = *c;
        else
          res = elemEnv.lookup(y.getOperand(0));
        writeScalarInt(outBuf.data() +
                           static_cast<size_t>(linear) * vo.elementBytes,
                       vo.elementBytes, res);
      }
      state.writes.push_back(StagedWrite{vo, std::move(outBuf)});
    }

    inFlightData[tid] = std::move(state);
    return success();
  }

  void commitFunctionalTask(Id tid) {
    auto it = inFlightData.find(tid);
    if (it == inFlightData.end())
      return;
    InFlightFunctional &state = it->second;
    for (const StagedWrite &sw : state.writes) {
      const RuntimeView &dst = sw.target;
      uint8_t *base = backings[dst.backingId].data();
      int64_t total = 1;
      for (int64_t s : dst.sizes)
        total *= s;
      std::vector<int64_t> idx(dst.sizes.size(), 0);
      for (int64_t linear = 0; linear < total; ++linear) {
        int64_t rem = linear;
        for (int d = static_cast<int>(dst.sizes.size()) - 1; d >= 0; --d) {
          idx[d] = dst.sizes[d] ? rem % dst.sizes[d] : 0;
          rem = dst.sizes[d] ? rem / dst.sizes[d] : 0;
        }
        int64_t off = dst.offset;
        for (size_t d = 0; d < idx.size(); ++d)
          off += idx[d] * dst.strides[d];
        std::memcpy(base + static_cast<size_t>(off) * dst.elementBytes,
                    sw.data.data() +
                        static_cast<size_t>(linear) * dst.elementBytes,
                    dst.elementBytes);
      }
    }
    for (const auto &[bid, off] : state.readElems) {
      auto rIt = backings[bid].elemReads.find(off);
      if (rIt != backings[bid].elemReads.end() && --rIt->second <= 0)
        backings[bid].elemReads.erase(rIt);
    }
    for (const auto &[bid, off] : state.writeElems) {
      auto wIt = backings[bid].elemWrites.find(off);
      if (wIt != backings[bid].elemWrites.end() && --wIt->second <= 0)
        backings[bid].elemWrites.erase(wIt);
    }
    inFlightData.erase(it);
  }

  bool allDone() const {
    if (!events.empty() || !pendingArrivals.empty())
      return false;
    for (const auto &[resName, eng] : engines) {
      for (const StreamInterpreter &st : eng.issuers)
        if (!st.finished() || !st.fifo.empty() || st.inflight != 0)
          return false;
    }
    return true;
  }

  bool streamCanAdvanceNow(const StreamInterpreter &st,
                           const Resource &r) const {
    if (st.finished())
      return false;
    const Frame &f = st.stack.back();
    if (f.it == f.block->end())
      return true;
    Operation *op = const_cast<Operation *>(&*f.it);
    if (isHardwareWorkOp(op, st))
      return st.capacity(r) > 0;
    if (auto wait = dyn_cast<WaitStoreOp>(op)) {
      auto c = getConstantIntValue(wait.getGeneration());
      int64_t generation = c ? *c : st.scalars.lookup(wait.getGeneration());
      if (generation < 0)
        return true; // stepZeroCost diagnoses the invalid generation.
      const RuntimeChannel &ch = channels[channelMap.lookup(wait.getRef())];
      return ch.slots[generation % ch.depth].completedStoreGeneration >=
             generation;
    }
    if (auto put = dyn_cast<PutEnterOp>(op)) {
      if (!st.capacity(r))
        return false;
      Id cid = channelMap.lookup(put.getRef());
      const RuntimeChannel &ch = channels[cid];
      RingCursor nextCur = st.putCursors.at(cid).next(ch.depth);
      const RuntimeSlot &s = ch.slots[nextCur.stage];
      return s.emptyPhase == nextCur.phase && s.state == RuntimeSlot::Empty;
    }
    if (auto get = dyn_cast<GetEnterOp>(op)) {
      if (!st.capacity(r))
        return false;
      Id cid = channelMap.lookup(get.getRef());
      const RuntimeChannel &ch = channels[cid];
      RingCursor nextCur = st.getCursors.at(cid).next(ch.depth);
      const RuntimeSlot &s = ch.slots[nextCur.stage];
      return s.fullPhase == nextCur.phase &&
             (s.state == RuntimeSlot::Full ||
              s.state == RuntimeSlot::Consuming);
    }
    return true;
  }

  Tick computeNextTimestamp() const {
    Tick next = events.empty() ? kNever : events.top().first;
    for (const auto &[resName, eng] : engines) {
      for (const StreamInterpreter &st : eng.issuers) {
        if (streamCanAdvanceNow(st, eng.r))
          return now + 1;
        if (st.fifo.empty())
          continue;
        Id head = st.fifo.front();
        bool ready = llvm::all_of(graph.nodes[head].deps,
                                  [&](Id d) { return isTaskDone(d); });
        if (!ready)
          continue;
        Tick unitReady = *std::min_element(eng.unitAvailable.begin(),
                                           eng.unitAvailable.end());
        next = std::min(next, std::max(unitReady, now + 1));
      }
    }
    return next;
  }

  void accumulateStalls(Tick elapsed) {
    for (const auto &[resName, eng] : engines) {
      for (const StreamInterpreter &st : eng.issuers) {
        auto add = [&](const char *reason) {
          Tick &counter = schedule.stalls[resName + reason];
          counter += std::min(elapsed, kNever - counter);
        };
        if (!st.finished()) {
          const Frame &f = st.stack.back();
          if (f.it != f.block->end()) {
            Operation *op = const_cast<Operation *>(&*f.it);
            if (!st.capacity(eng.r) &&
                (isHardwareWorkOp(op, st) || isa<PutEnterOp, GetEnterOp>(op)))
              add(st.inflight == eng.r.maxInflight ? ".inflight" : ".fifo");
            else if (isa<PutEnterOp, GetEnterOp>(op))
              add(".buffer");
            else if (isa<WaitStoreOp>(op))
              add(".store_completion");
          }
        }
        if (st.fifo.empty())
          continue;
        Id head = st.fifo.front();
        bool ready = llvm::all_of(graph.nodes[head].deps,
                                  [&](Id d) { return isTaskDone(d); });
        if (ready) {
          if (*std::min_element(eng.unitAvailable.begin(),
                                eng.unitAvailable.end()) > now)
            add(".unit");
        } else {
          add(".dependency");
        }
      }
    }
  }

  LogicalResult reportDeadlock() {
    std::string detail;
    for (const auto &[resName, eng] : engines) {
      for (const StreamInterpreter &st : eng.issuers) {
        if (st.finished() && st.fifo.empty())
          continue;
        if (!detail.empty())
          detail += "; ";
        detail += "@" + (st.engine.empty() ? resName : st.engine) + "[" +
                  std::to_string(st.issuer) + "]";
        if (!st.waitReason.empty())
          detail += " (" + st.waitReason + ")";
        else if (!st.fifo.empty())
          detail += " (FIFO head #" + std::to_string(st.fifo.front()) +
                    " waiting on dependencies)";
      }
    }
    return program.emitOpError("deadlock in ARef in-order simulation: ")
           << detail;
  }

  void finalizeMetrics() {
    schedule.makespan = now;
    Id count = static_cast<Id>(graph.nodes.size());
    std::vector<Tick> cp(count, 0);
    std::map<std::string, Tick> serviceTicks;
    for (Id i = 0; i < count; ++i) {
      const Node &n = graph.nodes[i];
      const Placement &p = schedule.placements[i];
      Tick lat = p.end - p.start;
      Tick bestPred = 0;
      for (Id d : n.deps)
        bestPred = std::max(bestPred, cp[d]);
      cp[i] = bestPred + lat;
      schedule.criticalPath = std::max(schedule.criticalPath, cp[i]);

      if (!n.resource.empty()) {
        auto &eng = engines.at(n.resource);
        Tick dur = timingIndependent
                       ? 0
                       : (eng.r.rate ? ceilDiv(n.work, eng.r.rate) : 0);
        Tick baseII = timingIndependent ? 1 : eng.r.initiationInterval;
        Tick interval = std::max(dur, baseII);
        serviceTicks[n.resource] += std::min(interval, lat);
        eng.service += eng.r.rate
                           ? static_cast<double>(n.work) / eng.r.rate
                           : std::min(schedule.makespan - p.start, interval);
      }
    }
    for (const auto &[resName, sum] : serviceTicks) {
      const Resource &r = machine.resources.at(resName);
      schedule.throughputBound =
          std::max(schedule.throughputBound, ceilDiv(sum, r.numUnits));
    }
    for (const auto &[resName, eng] : engines) {
      double cap = static_cast<double>(eng.r.numUnits) * schedule.makespan;
      schedule.utilization[resName] = cap ? eng.busy / cap : 0.0;
      schedule.throughput[resName] = cap ? eng.service / cap : 0.0;
    }
  }

  llvm::json::Object buildReportJson() {
    ScheduleReport rep;
    rep.add(graph, schedule);
    llvm::json::Object obj = rep.take();
    obj["kernel"] = fn.getName();
    obj["machine"] = machineToJson(machine);
    obj["tile_m"] = logicalTm;
    obj["tile_n"] = logicalTn;
    if (auto p = program->getAttrOfType<StringAttr>("aref.pipeline"))
      obj["pipeline"] = p.getValue();
    else
      obj["pipeline"] = "both";
    if (auto o = program->getAttrOfType<StringAttr>("aref.order"))
      obj["order"] = o.getValue();
    else
      obj["order"] = "nm";
    if (auto d = program->getAttrOfType<IntegerAttr>("aref.depth"))
      obj["depth"] = d.getInt();
    else
      obj["depth"] = 2;
    if (auto w = program->getAttrOfType<IntegerAttr>("aref.window"))
      obj["window"] = w.getInt();
    else
      obj["window"] = 1;
    if (auto r = program->getAttrOfType<BoolAttr>("aref.reuse"))
      obj["reuse"] = r.getValue();
    else
      obj["reuse"] = false;
    return obj;
  }
};

struct SimulatePass : PassWrapper<SimulatePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SimulatePass)
  SimulatePass() = default;
  SimulatePass(const SimulatePass &other) : PassWrapper(other) {}

  Option<std::string> machineFile{
      *this, "machine",
      llvm::cl::desc("Optional override machine JSON (costs & capacities)")};
  Option<bool> print{*this, "print", llvm::cl::init(false),
                     llvm::cl::desc("Print JSON simulation report on stderr")};
  Option<bool> checkFunctional{
      *this, "check-functional", llvm::cl::init(false),
      llvm::cl::desc(
          "Execute tensor payloads and verify numerical GEMM output")};

  StringRef getArgument() const final { return "aref-simulate"; }
  StringRef getDescription() const final {
    return "Independently simulate a multi-issuer in-order ARef program";
  }

  void runOnOperation() final {
    ModuleOp module = getOperation();
    if (failed(verifyARef(module)))
      return signalPassFailure();

    std::optional<Machine> overrideMachine;
    if (!machineFile.getValue().empty()) {
      auto buf = llvm::MemoryBuffer::getFile(machineFile.getValue());
      if (!buf) {
        module.emitError("cannot open ARef machine: ")
            << buf.getError().message();
        return signalPassFailure();
      }
      Machine parsed;
      if (failed(parseMachineJson(module, (*buf)->getBuffer(), parsed)))
        return signalPassFailure();
      overrideMachine = std::move(parsed);
    }

    llvm::json::Array reports;
    for (auto fn : module.getOps<func::FuncOp>()) {
      if (fn.isExternal())
        continue;
      std::vector<SimTensor> tensors;
      std::vector<uint8_t> initOutSnapshot;
      std::optional<GemmSpec> gemmSpec;
      if (checkFunctional) {
        ScopedDiagnosticHandler ignore(fn.getContext(),
                                       [](Diagnostic &) { return success(); });
        if (auto gs = analyzeARefProgramGemm(fn); succeeded(gs))
          gemmSpec = *gs;

        uint64_t rng = 0x9e3779b97f4a7c15ULL;
        auto nextRand = [&]() -> uint64_t {
          rng ^= rng >> 12;
          rng ^= rng << 25;
          rng ^= rng >> 27;
          return rng * 2685821657736338717ULL;
        };

        tensors.resize(fn.getNumArguments());
        for (auto [idx, arg] : llvm::enumerate(fn.getArguments())) {
          auto mr = dyn_cast<MemRefType>(arg.getType());
          if (!mr || !mr.hasStaticShape()) {
            fn.emitError("functional ARef simulation requires static memrefs");
            return signalPassFailure();
          }
          unsigned eb = std::max<unsigned>(
              1, llvm::divideCeil(mr.getElementTypeBitWidth(), 8));
          SmallVector<int64_t> strides;
          int64_t off = 0;
          if (failed(mr.getStridesAndOffset(strides, off)) || off != 0) {
            fn.emitError("functional ARef simulation requires zero-offset "
                         "strided memrefs");
            return signalPassFailure();
          }
          int64_t maxSpan = 0;
          bool emptyDim = false;
          for (size_t d = 0; d < mr.getShape().size(); ++d) {
            if (mr.getDimSize(d) == 0)
              emptyDim = true;
            else
              maxSpan += (mr.getDimSize(d) - 1) * strides[d];
          }
          int64_t count = emptyDim ? 0 : (maxSpan + 1);
          SimTensor &st = tensors[idx];
          st.elementBytes = eb;
          st.sizes.assign(mr.getShape().begin(), mr.getShape().end());
          st.strides.assign(strides.begin(), strides.end());
          st.bytes.resize(static_cast<size_t>(count) * eb, 0);
          for (size_t bIdx = 0; bIdx < st.bytes.size(); ++bIdx)
            st.bytes[bIdx] = static_cast<uint8_t>(nextRand() & 0xff);
          if (eb == 1 && st.bytes.size() >= 2) {
            st.bytes[0] = static_cast<uint8_t>(-128);
            st.bytes[1] = static_cast<uint8_t>(127);
          } else if (eb == 4 && st.bytes.size() >= 8) {
            int32_t hi = INT32_MAX, lo = INT32_MIN;
            std::memcpy(st.bytes.data(), &hi, 4);
            std::memcpy(st.bytes.data() + 4, &lo, 4);
          }
        }
        if (gemmSpec && !tensors.empty()) {
          size_t cIdx = gemmSpec->zero ? (tensors.size() - 1) : 2;
          initOutSnapshot = tensors[cIdx].bytes;
        }
      }

      SimulationResult res;
      if (failed(simulateARefProgram(
              fn, res, overrideMachine ? &*overrideMachine : nullptr,
              checkFunctional ? &tensors : nullptr)))
        return signalPassFailure();

      if (checkFunctional && gemmSpec && gemmSpec->m > 0 && gemmSpec->n > 0) {
        const SimTensor &tA = tensors[0];
        const SimTensor &tB = tensors[1];
        const SimTensor &tD = tensors.back();
        bool hasTr = !fn.getOps<memref::TransposeOp>().empty();
        for (int64_t r = 0; r < gemmSpec->m; ++r) {
          for (int64_t c = 0; c < gemmSpec->n; ++c) {
            uint32_t acc = 0;
            if (!gemmSpec->zero) {
              const SimTensor &tC = tensors[2];
              int64_t cOff = r * tC.strides[0] + c * tC.strides[1];
              std::memcpy(&acc, initOutSnapshot.data() + cOff * 4, 4);
            }
            for (int64_t k = 0; k < gemmSpec->k; ++k) {
              int8_t av = static_cast<int8_t>(
                  tA.bytes[r * tA.strides[0] + k * tA.strides[1]]);
              int64_t bOff = hasTr ? (c * tB.strides[0] + k * tB.strides[1])
                                   : (k * tB.strides[0] + c * tB.strides[1]);
              int8_t bv = static_cast<int8_t>(tB.bytes[bOff]);
              int32_t prod =
                  static_cast<int32_t>(av) * static_cast<int32_t>(bv);
              acc += static_cast<uint32_t>(prod);
            }
            int32_t expectedVal = static_cast<int32_t>(acc);
            if (gemmSpec->relu && expectedVal < 0)
              expectedVal = 0;
            int32_t gotVal = 0;
            int64_t dOff = r * tD.strides[0] + c * tD.strides[1];
            std::memcpy(&gotVal, tD.bytes.data() + dOff * 4, 4);
            if (gotVal != expectedVal) {
              fn.emitError("functional ARef simulation mismatch at (")
                  << r << ", " << c << "): got " << gotVal << ", expected "
                  << expectedVal;
              return signalPassFailure();
            }
          }
        }
      }

      reports.push_back(std::move(res.report));
    }
    if (print) {
      if (reports.size() == 1)
        llvm::errs() << reports.front() << '\n';
      else
        llvm::errs() << llvm::json::Value(std::move(reports)) << '\n';
    }
  }
};

struct PrintSchedulePass
    : PassWrapper<PrintSchedulePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrintSchedulePass)
  PrintSchedulePass() = default;
  PrintSchedulePass(const PrintSchedulePass &other) : PassWrapper(other) {}

  Option<std::string> machineFile{
      *this, "machine",
      llvm::cl::desc("Optional override machine JSON (costs & capacities)")};

  StringRef getArgument() const final { return "aref-print-schedule"; }
  StringRef getDescription() const final {
    return "Simulate and print the ARef multi-issuer execution trace as JSON";
  }
  void runOnOperation() final {
    ModuleOp module = getOperation();
    if (failed(verifyARef(module)))
      return signalPassFailure();

    std::optional<Machine> overrideMachine;
    if (!machineFile.getValue().empty()) {
      auto buf = llvm::MemoryBuffer::getFile(machineFile.getValue());
      if (!buf) {
        module.emitError("cannot open ARef machine: ")
            << buf.getError().message();
        return signalPassFailure();
      }
      Machine parsed;
      if (failed(parseMachineJson(module, (*buf)->getBuffer(), parsed)))
        return signalPassFailure();
      overrideMachine = std::move(parsed);
    }

    llvm::json::Array reports;
    for (auto fn : module.getOps<func::FuncOp>()) {
      if (fn.isExternal())
        continue;
      SimulationResult res;
      if (failed(simulateARefProgram(
              fn, res, overrideMachine ? &*overrideMachine : nullptr)))
        return signalPassFailure();
      reports.push_back(std::move(res.report));
    }
    if (reports.size() == 1)
      llvm::errs() << reports.front() << '\n';
    else
      llvm::errs() << llvm::json::Value(std::move(reports)) << '\n';
  }
};

} // namespace

LogicalResult simulateARefProgram(func::FuncOp fn, SimulationResult &result,
                                  const Machine *machineOverride,
                                  std::vector<SimTensor> *tensors,
                                  bool timingIndependentCheck) {
  if (fn.isExternal())
    return success();

  auto programs = fn.getOps<ProgramOp>();
  if (programs.empty()) {
    Machine m = machineOverride ? *machineOverride : defaultMachine();
    Schedule s;
    for (const auto &[name, r] : m.resources) {
      s.utilization[name] = 0.0;
      s.throughput[name] = 0.0;
    }
    ScheduleReport rep;
    rep.add(Graph{}, s);
    llvm::json::Object obj = rep.take();
    obj["kernel"] = fn.getName();
    obj["machine"] = machineToJson(m);
    obj["pipeline"] = "serial";
    obj["order"] = "nm";
    obj["tile_m"] = 32;
    obj["tile_n"] = 32;
    obj["depth"] = 1;
    obj["window"] = 1;
    obj["reuse"] = false;
    result.machine = std::move(m);
    result.schedule = std::move(s);
    result.report = std::move(obj);
    return success();
  }

  ProgramOp program = *programs.begin();
  Machine embedded;
  if (failed(parseProgramMachine(program, embedded)))
    return failure();

  Machine active = embedded;
  if (machineOverride) {
    active = *machineOverride;
    for (const auto &[eng, res] : embedded.engines)
      if (!active.engines.count(eng) && active.resources.count(res))
        active.engines[eng] = res;
    if (std::string err = active.validate(); !err.empty())
      return program.emitOpError("invalid override ARef machine: ") << err;
    for (auto streamOp : program.getBody().front().getOps<WithOp>()) {
      auto origRes = resolveStreamResource(streamOp, embedded);
      auto newRes = resolveStreamResource(streamOp, active);
      if (failed(origRes) || failed(newRes) || *origRes != *newRes)
        return streamOp.emitOpError("override ARef machine topology is "
                                    "incompatible with program streams");
    }
  }

  ProgramSimulator sim(fn, program, active, tensors, timingIndependentCheck);
  return sim.run(result);
}

void registerARefSimulatorPasses() {
  PassRegistration<SimulatePass>();
  PassRegistration<PrintSchedulePass>();
}

} // namespace buddy::aref
