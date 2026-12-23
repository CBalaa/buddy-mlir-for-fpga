//===- ARefSimulator.cpp - Independent in-order multi-issuer simulator ----===//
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
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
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
  // Coordinate origin in root tensor (for GEMM slice identification).
  std::vector<int64_t> rootOffsets;
  bool transposedRoot = false;
  bool unitStepFromRoot = true;
  unsigned elementBytes = 1;
};

struct RuntimeSlot {
  enum State { Empty, Producing, Full, Consuming } state = Empty;
  std::string name;
  int64_t backingId = -1;
  Id generation = -1;
  Id expected = 0;
  Id remaining = 0;
  std::set<Id> acquired, activeReaders;
  bool writerActive = false;
  Id lastPublishNode = -1;
  std::vector<Id> lastReleaseNodes;
  Id lastProducerTask = -1;
  int64_t tileM = -1, tileN = -1;
  SmallVector<Id, 2> unlocatedTasks;
  std::vector<RuntimeView> publishedRegions;
};

struct RuntimeChannel {
  Id id = -1;
  CreateOp op;
  std::string role;
  int64_t depth = 1;
  MemRefType elementType;
  unsigned elementBytes = 1;
  bool destroyed = false;
  std::vector<RuntimeSlot> slots;
};

struct LeaseRecord {
  Id id = -1;
  LeaseKind kind = LeaseKind::Read;
  Id channelId = -1;
  int64_t slot = 0;
  Id generation = 0;
  Id readerId = -1;
  Id enterNodeId = -1;
  bool active = true;
  std::vector<Id> taskUses;
};

struct PendingCallback {
  enum Kind { Publish, Release } kind = Publish;
  Operation *exitOp = nullptr;
  Id channelId = -1;
  int64_t slot = 0;
  Id generation = 0;
  Id readerId = -1;
  Id enterNodeId = -1;
  std::vector<Id> waitTasks;
  int64_t m = -1, n = -1, panel = -1;
};

struct StagedWrite {
  RuntimeView target;
  std::vector<uint8_t> data; // packed row-major elements matching target.sizes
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

struct StreamInterpreter {
  std::string resource;
  std::string engine;
  int64_t issuer = 0;
  WithOp streamOp;
  std::vector<Frame> stack;

  DenseMap<Value, int64_t> scalars;
  DenseMap<Value, RuntimeView> views;
  DenseMap<Value, Id> leases;
  DenseMap<Value, Id> tokens;

  std::vector<Id> fifo;
  Id inflight = 0;
  int64_t pcCounter = 0;
  Id lastWaitNode = -1;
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
      : r(r), issuers(r.numIssuers), unitAvailable(r.numUnits, 0),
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

class ProgramSimulator {
  func::FuncOp fn;
  ProgramOp program;
  Machine machine;
  std::vector<SimTensor> *tensors = nullptr;
  bool timingIndependent = false;

  std::vector<BackingStorage> backings;
  DenseMap<Value, Id> channelMap;
  std::vector<RuntimeChannel> channels;
  std::vector<LeaseRecord> leaseRecords;
  std::vector<PendingCallback> pendingCallbacks;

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

  // Inferred logical tile dimensions for reporting M/N/K coordinates.
  int64_t logicalTm = 32, logicalTn = 32;
  int64_t fullM = 0, fullN = 0, fullK = 0;
  bool looksLikeGemm = false;
  std::map<std::tuple<std::string, int64_t, int64_t>, int64_t> inferredPanels;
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
        if (auto cp = dyn_cast<CopyOp>(op))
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

    // Evaluate top-level constants/views in fn.front() before ProgramOp.
    for (Operation &op : fn.front()) {
      if (&op == program.getOperation())
        break;
      if (failed(evalGlobalPureOp(&op)))
        return failure();
    }

    // Process ProgramOp body: CreateOp, pure constants/views, WithOp,
    // DestroyOp.
    for (Operation &op : program.getBody().front()) {
      if (auto create = dyn_cast<CreateOp>(op)) {
        RefType rt = create.getRef().getType();
        MemRefType mt = rt.getElementType();
        unsigned elemBytes = std::max<unsigned>(
            1, llvm::divideCeil(mt.getElementTypeBitWidth(), 8));
        int64_t elems = 1;
        for (int64_t d : mt.getShape())
          elems *= d;

        RuntimeChannel ch;
        ch.id = static_cast<Id>(channels.size());
        ch.op = create;
        if (auto r = create->getAttrOfType<StringAttr>("aref.role"))
          ch.role = r.str();
        ch.depth = rt.getDepth();
        ch.elementType = mt;
        ch.elementBytes = elemBytes;
        ch.slots.resize(ch.depth);
        std::string prefix =
            !ch.role.empty() ? ch.role : ("ch" + std::to_string(ch.id));
        if (!ch.role.empty()) {
          // Disambiguate multiple channels sharing the same role name.
          int sameRoleCount = 0;
          for (const auto &prev : channels)
            if (prev.role == ch.role)
              ++sameRoleCount;
          if (sameRoleCount > 0)
            prefix += std::to_string(sameRoleCount);
        }
        for (int64_t s = 0; s < ch.depth; ++s) {
          BackingStorage bs;
          bs.channelId = ch.id;
          bs.slotIndex = s;
          bs.elementBytes = elemBytes;
          bs.shape.assign(mt.getShape().begin(), mt.getShape().end());
          if (tensors)
            bs.ownedBytes.assign(static_cast<size_t>(elems) * elemBytes, 0);
          int64_t bid = static_cast<int64_t>(backings.size());
          backings.push_back(std::move(bs));
          ch.slots[s].backingId = bid;
          ch.slots[s].name = prefix + "[" + std::to_string(s) + "]";
        }
        channelMap[create.getRef()] = ch.id;
        channels.push_back(std::move(ch));
      } else if (auto streamOp = dyn_cast<WithOp>(op)) {
        auto resName = resolveStreamResource(streamOp, machine);
        if (failed(resName))
          return failure();
        EngineState &eng = engines.at(*resName);
        StreamInterpreter &st = eng.issuers[streamOp.getIssuer()];
        st.resource = *resName;
        st.engine = streamOp.getEngine().str();
        st.issuer = streamOp.getIssuer();
        st.streamOp = streamOp;
        st.scalars = globalScalars;
        st.views = globalViews;
        Block &b = streamOp.getBody().front();
        if (!b.empty())
          st.stack.push_back(
              Frame{Frame::StreamRoot, &b, b.begin(), {}, 0, 0, 1, false, {}});
      } else if (auto destroy = dyn_cast<DestroyOp>(op)) {
        auto it = channelMap.find(destroy.getRef());
        if (it == channelMap.end() || channels[it->second].destroyed)
          return destroy.emitOpError(
              "destroy of unknown or already retired ARef channel");
        channels[it->second].destroyed = true;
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

    // Final exit checks: no active leases, no pending callbacks, all slots
    // Empty.
    for (const auto &lr : leaseRecords) {
      if (lr.active)
        return program.emitOpError("live ARef lease at program exit");
    }
    if (!pendingCallbacks.empty())
      return program.emitOpError(
          "pending ARef publication/return callback at exit");
    for (auto &ch : channels) {
      for (const auto &s : ch.slots) {
        if (s.state != RuntimeSlot::Empty)
          return ch.op.emitOpError("channel destroyed or exited without "
                                   "complete reader returns on ")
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

  RuntimeView makeSlotView(const RuntimeChannel &ch, int64_t slot) const {
    MemRefType mt = ch.elementType;
    SmallVector<int64_t> strides;
    int64_t off = 0;
    (void)mt.getStridesAndOffset(strides, off);
    RuntimeView v;
    v.backingId = ch.slots[slot].backingId;
    v.offset = 0;
    v.sizes.assign(mt.getShape().begin(), mt.getShape().end());
    v.strides.assign(strides.begin(), strides.end());
    v.rootOffsets.assign(mt.getRank(), 0);
    v.elementBytes = ch.elementBytes;
    return v;
  }

  // Fire any PendingCallback whose `waitTasks` have all completed.
  LogicalResult fireReadyCallbacks(bool &progressed) {
    for (size_t i = 0; i < pendingCallbacks.size();) {
      const PendingCallback &cb = pendingCallbacks[i];
      if (!llvm::all_of(cb.waitTasks,
                        [&](Id tid) { return isTaskDone(tid); })) {
        ++i;
        continue;
      }
      RuntimeChannel &ch = channels[cb.channelId];
      RuntimeSlot &s = ch.slots[cb.slot];
      Node n;
      n.buffer = s.name;
      n.slot = cb.slot;
      n.generation = cb.generation;
      n.readers = s.expected;
      n.m = cb.m;
      n.n = cb.n;
      n.panel = cb.panel;
      n.deps = cb.waitTasks;
      if (cb.enterNodeId >= 0)
        n.deps.push_back(cb.enterNodeId);

      if (cb.kind == PendingCallback::Publish) {
        if (s.state != RuntimeSlot::Producing || s.generation != cb.generation)
          return emitError(cb.exitOp->getLoc(),
                           "publication callback on non-Producing ARef slot ")
                 << s.name;
        n.kind = "publish";
        n.source = ch.id;
        s.state = RuntimeSlot::Full;
        s.writerActive = false;
        Id pid = appendNode(std::move(n),
                            {-1, -1, now, now, now, now, sequence++, 0, 0},
                            /*alreadyDone=*/true);
        s.lastPublishNode = pid;
      } else {
        if (s.state != RuntimeSlot::Consuming ||
            s.generation != cb.generation ||
            !s.activeReaders.erase(cb.readerId))
          return emitError(cb.exitOp->getLoc(),
                           "invalid reader release callback on ARef slot ")
                 << s.name;
        n.kind = "release";
        n.source = cb.readerId;
        Id rid = appendNode(std::move(n),
                            {-1, -1, now, now, now, now, sequence++, 0, 0},
                            /*alreadyDone=*/true);
        s.lastReleaseNodes.push_back(rid);
        if (s.remaining == 0 && s.activeReaders.empty())
          s.state = RuntimeSlot::Empty;
      }
      pendingCallbacks.erase(pendingCallbacks.begin() + i);
      progressed = true;
    }
    return success();
  }

  // Drain non-blocking control flow, pure arithmetic, and `*.exit` callbacks
  // on `st`, plus optionally advance `enter` / `wait` when `allowGates` is
  // true. Sets `blocked = true` if PC is stopped at an unready gate or hardware
  // task.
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

      if (isa<CopyOp, ExecuteOp>(op)) {
        atHardwareTask = true;
        st.waitReason.clear();
        return success();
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
        int64_t cond = st.scalars.lookup(ifOp.getCondition());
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

      // Non-blocking completion callback registrations: put.exit / modify.exit
      // / get.exit. Always execute immediately without consuming issue_width.
      if (isa<PutExitOp, ModifyExitOp, GetExitOp>(op)) {
        Value leaseVal = op->getOperand(0);
        auto it = st.leases.find(leaseVal);
        if (it == st.leases.end() || !leaseRecords[it->second].active)
          return op->emitOpError("unmatched or already returned ARef lease");
        LeaseRecord &lr = leaseRecords[it->second];
        ValueRange doneRange =
            isa<PutExitOp>(op)      ? cast<PutExitOp>(op).getDone()
            : isa<ModifyExitOp>(op) ? cast<ModifyExitOp>(op).getDone()
                                    : cast<GetExitOp>(op).getDone();
        std::vector<Id> waitIds;
        for (Value tok : doneRange) {
          Id tid = st.tokens.count(tok) ? st.tokens[tok] : -1;
          if (tid >= 0)
            waitIds.push_back(tid);
        }
        if (lr.taskUses.empty())
          return op->emitOpError(isa<GetExitOp>(op)
                                     ? "return lacks last read completion"
                                     : "publication lacks write completion");
        PendingCallback cb;
        cb.kind = isa<GetExitOp>(op) ? PendingCallback::Release
                                     : PendingCallback::Publish;
        cb.exitOp = op;
        cb.channelId = lr.channelId;
        cb.slot = lr.slot;
        cb.generation = lr.generation;
        cb.readerId = lr.readerId;
        cb.enterNodeId = lr.enterNodeId;
        cb.waitTasks = std::move(waitIds);
        if (!lr.taskUses.empty()) {
          const Node &lastUse = graph.nodes[lr.taskUses.back()];
          cb.m = lastUse.m;
          cb.n = lastUse.n;
          cb.panel = lastUse.panel;
          if (lr.enterNodeId >= 0) {
            Node &en = graph.nodes[lr.enterNodeId];
            if (en.m < 0) {
              en.m = lastUse.m;
              en.n = lastUse.n;
              en.panel = lastUse.panel;
            }
          }
        }
        lr.active = false;
        st.leases.erase(it);
        pendingCallbacks.push_back(std::move(cb));
        ++f.it;
        ++st.pcCounter;
        progressed = true;
        if (failed(fireReadyCallbacks(progressed)))
          return failure();
        continue;
      }

      // Blocking PC gates: WaitOp, PutEnterOp, ModifyEnterOp, GetEnterOp.
      if (auto waitOp = dyn_cast<WaitOp>(op)) {
        std::vector<Id> deps;
        bool blocked = false;
        for (Value tok : waitOp.getTokens()) {
          Id tid = st.tokens.count(tok) ? st.tokens[tok] : -1;
          if (tid >= 0) {
            deps.push_back(tid);
            if (!isTaskDone(tid))
              blocked = true;
          }
        }
        if (blocked) {
          st.waitReason = "waiting on local token completion at aref.wait";
          return success();
        }
        Node n;
        n.kind = "await";
        n.engine = st.engine;
        n.pc = st.pcCounter++;
        n.deps = std::move(deps);
        if (st.lastWaitNode >= 0)
          n.deps.push_back(st.lastWaitNode);
        st.lastWaitNode = appendNode(
            std::move(n), {st.issuer, -1, now, now, now, now, sequence++, 0, 0},
            /*alreadyDone=*/true);
        st.waitReason.clear();
        ++f.it;
        progressed = true;
        continue;
      }

      if (isa<PutEnterOp, ModifyEnterOp, GetEnterOp>(op)) {
        if (!allowGates)
          return success();
        if (!st.capacity(resCfg)) {
          st.waitReason = "issuer FIFO or inflight limit full before enter";
          return success();
        }
        auto evalScalar = [&](Value v, int64_t &out) -> LogicalResult {
          if (auto c = getConstantIntValue(v)) {
            out = *c;
            return success();
          }
          auto it = st.scalars.find(v);
          if (it == st.scalars.end())
            return op->emitOpError("unknown index operand in ARef enter");
          out = it->second;
          return success();
        };

        if (auto put = dyn_cast<PutEnterOp>(op)) {
          Id cid = channelMap.lookup(put.getRef());
          RuntimeChannel &ch = channels[cid];
          int64_t slot = 0, gen = 0, readers = 1;
          if (failed(evalScalar(put.getSlot(), slot)) ||
              failed(evalScalar(put.getGeneration(), gen)) ||
              (put.getReaders() &&
               failed(evalScalar(put.getReaders(), readers))))
            return failure();
          if (slot < 0 || slot >= ch.depth)
            return put.emitOpError("ARef slot index out of bounds: ") << slot;
          if (gen < 0)
            return put.emitOpError("expected nonnegative ARef generation");
          if (readers < 1)
            return put.emitOpError("expected positive ARef reader count");
          RuntimeSlot &s = ch.slots[slot];
          if (s.state != RuntimeSlot::Empty) {
            if (gen <= s.generation)
              return put.emitOpError("overwrite before all readers have "
                                     "returned or stale generation");
            st.waitReason = "waiting for " + s.name + " Empty (gen " +
                            std::to_string(s.generation) + " still active)";
            return success();
          }
          if (gen <= s.generation)
            return put.emitOpError("ARef generations must increase");

          s.state = RuntimeSlot::Producing;
          s.generation = gen;
          s.expected = readers;
          s.remaining = readers;
          s.acquired.clear();
          s.activeReaders.clear();
          s.publishedRegions.clear();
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
          n.slot = slot;
          n.generation = gen;
          n.readers = readers;
          n.deps = s.lastReleaseNodes;
          if (st.lastWaitNode >= 0)
            n.deps.push_back(st.lastWaitNode);
          s.lastReleaseNodes.clear();
          Id nid =
              appendNode(std::move(n),
                         {st.issuer, -1, now, now, now, now, sequence++, 0, 0},
                         /*alreadyDone=*/true);

          Id lid = static_cast<Id>(leaseRecords.size());
          leaseRecords.push_back(
              {lid, LeaseKind::Write, cid, slot, gen, -1, nid, true, {}});
          st.leases[put.getLease()] = lid;
          st.views[put.getBuffer()] = makeSlotView(ch, slot);
          st.waitReason.clear();
          ++f.it;
          progressed = true;
          continue;
        }

        if (auto mod = dyn_cast<ModifyEnterOp>(op)) {
          Id cid = channelMap.lookup(mod.getRef());
          RuntimeChannel &ch = channels[cid];
          int64_t slot = 0, fromGen = 0, toGen = 0, readers = 1;
          if (failed(evalScalar(mod.getSlot(), slot)) ||
              failed(evalScalar(mod.getFromGeneration(), fromGen)) ||
              failed(evalScalar(mod.getToGeneration(), toGen)) ||
              (mod.getReaders() &&
               failed(evalScalar(mod.getReaders(), readers))))
            return failure();
          if (slot < 0 || slot >= ch.depth)
            return mod.emitOpError("ARef slot index out of bounds: ") << slot;
          if (fromGen < 0 || toGen <= fromGen)
            return mod.emitOpError(
                "ARef modify.enter generations must increase");
          if (readers < 1)
            return mod.emitOpError("expected positive ARef reader count");
          RuntimeSlot &s = ch.slots[slot];
          if (s.generation > fromGen)
            return mod.emitOpError(
                "modify.enter must match the published ARef generation");
          if (s.generation < fromGen || s.state == RuntimeSlot::Empty ||
              s.state == RuntimeSlot::Producing) {
            st.waitReason = "waiting for " + s.name + " Full gen " +
                            std::to_string(fromGen);
            return success();
          }
          if (s.state != RuntimeSlot::Full || s.expected != 1 ||
              s.remaining != 1 || !s.activeReaders.empty())
            return mod.emitOpError(
                "modify.enter requires an exclusive Full single-reader slot");

          s.state = RuntimeSlot::Producing;
          s.generation = toGen;
          s.expected = readers;
          s.remaining = readers;
          s.acquired.clear();
          s.activeReaders.clear();
          s.writerActive = true;

          Node n;
          n.kind = "modify_enter";
          n.engine = st.engine;
          n.pc = st.pcCounter++;
          n.source = cid;
          n.buffer = s.name;
          n.slot = slot;
          n.fromGeneration = fromGen;
          n.generation = toGen;
          n.readers = readers;
          if (s.lastPublishNode >= 0)
            n.deps.push_back(s.lastPublishNode);
          if (st.lastWaitNode >= 0)
            n.deps.push_back(st.lastWaitNode);
          Id nid =
              appendNode(std::move(n),
                         {st.issuer, -1, now, now, now, now, sequence++, 0, 0},
                         /*alreadyDone=*/true);

          Id lid = static_cast<Id>(leaseRecords.size());
          leaseRecords.push_back(
              {lid, LeaseKind::Modify, cid, slot, toGen, -1, nid, true, {}});
          st.leases[mod.getLease()] = lid;
          st.views[mod.getBuffer()] = makeSlotView(ch, slot);
          st.waitReason.clear();
          ++f.it;
          progressed = true;
          continue;
        }

        if (auto get = dyn_cast<GetEnterOp>(op)) {
          Id cid = channelMap.lookup(get.getRef());
          RuntimeChannel &ch = channels[cid];
          int64_t slot = 0, gen = 0;
          if (failed(evalScalar(get.getSlot(), slot)) ||
              failed(evalScalar(get.getGeneration(), gen)))
            return failure();
          if (slot < 0 || slot >= ch.depth)
            return get.emitOpError("ARef slot index out of bounds: ") << slot;
          if (gen < 0)
            return get.emitOpError("expected nonnegative ARef generation");
          RuntimeSlot &s = ch.slots[slot];
          if (s.generation > gen)
            return get.emitOpError(
                "read must depend on the matching published generation");
          if (s.generation < gen || s.state == RuntimeSlot::Empty ||
              s.state == RuntimeSlot::Producing) {
            st.waitReason =
                "waiting for " + s.name + " Full gen " + std::to_string(gen);
            return success();
          }
          if ((s.state != RuntimeSlot::Full &&
               s.state != RuntimeSlot::Consuming) ||
              s.remaining <= 0)
            return get.emitOpError("too many readers for this generation");

          --s.remaining;
          Id readerId = nextReaderId++;
          s.acquired.insert(readerId);
          s.activeReaders.insert(readerId);
          s.state = RuntimeSlot::Consuming;

          Node n;
          n.kind = "acquire";
          n.engine = st.engine;
          n.pc = st.pcCounter++;
          n.source = readerId;
          n.buffer = s.name;
          n.slot = slot;
          n.generation = gen;
          n.readers = s.expected;
          if (s.lastPublishNode >= 0)
            n.deps.push_back(s.lastPublishNode);
          if (st.lastWaitNode >= 0)
            n.deps.push_back(st.lastWaitNode);
          Id nid =
              appendNode(std::move(n),
                         {st.issuer, -1, now, now, now, now, sequence++, 0, 0},
                         /*alreadyDone=*/true);

          Id lid = static_cast<Id>(leaseRecords.size());
          leaseRecords.push_back(
              {lid, LeaseKind::Read, cid, slot, gen, readerId, nid, true, {}});
          st.leases[get.getLease()] = lid;
          st.views[get.getBuffer()] = makeSlotView(ch, slot);
          st.waitReason.clear();
          ++f.it;
          progressed = true;
          continue;
        }
      }

      // Pure scalar or view operation.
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
      if (failed(fireReadyCallbacks(progressed)))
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
    if (st.lastWaitNode >= 0)
      n.deps.push_back(st.lastWaitNode);

    ValueRange depVals = isa<CopyOp>(op) ? cast<CopyOp>(op).getDeps()
                                         : cast<ExecuteOp>(op).getDeps();
    SmallVector<LeaseRecord *> usedLeases;
    for (Value dep : depVals) {
      if (isa<buddy::aref::TokenType>(dep.getType())) {
        Id tid = st.tokens.count(dep) ? st.tokens[dep] : -1;
        if (tid >= 0)
          n.deps.push_back(tid);
      } else if (isa<buddy::aref::LeaseType>(dep.getType())) {
        auto it = st.leases.find(dep);
        if (it == st.leases.end() || !leaseRecords[it->second].active)
          return op->emitOpError("task uses an expired ARef lease");
        LeaseRecord &lr = leaseRecords[it->second];
        if (lr.enterNodeId >= 0)
          n.deps.push_back(lr.enterNodeId);
        usedLeases.push_back(&lr);
      }
    }

    DenseMap<Value, RuntimeView> localViews;
    DenseMap<Value, int64_t> localScalars;

    if (auto copy = dyn_cast<CopyOp>(op)) {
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
          if (auto pAttr = copy->getAttrOfType<IntegerAttr>("aref.panel"))
            n.panel = pAttr.getInt();
          if (auto nAttr = copy->getAttrOfType<IntegerAttr>("aref.n"))
            n.n = nAttr.getInt();
        } else if (srcB.argIndex == 1 && src.sizes.size() == 2) {
          n.kind = "load_b";
          n.k = src.rootOffsets[0];
          n.n = src.rootOffsets[1] / logicalTn;
          n.width = src.sizes[0];
          n.cols = src.sizes[1];
          if (auto pAttr = copy->getAttrOfType<IntegerAttr>("aref.panel"))
            n.panel = pAttr.getInt();
          if (auto mAttr = copy->getAttrOfType<IntegerAttr>("aref.m"))
            n.m = mAttr.getInt();
        } else if (srcB.argIndex == 2 && dstB.channelId >= 0 &&
                   src.sizes.size() == 2) {
          n.kind = "load_c";
          n.m = src.rootOffsets[0] / logicalTm;
          n.n = src.rootOffsets[1] / logicalTn;
          n.rows = src.sizes[0];
          n.cols = src.sizes[1];
          RuntimeSlot &accSlot = channels[dstB.channelId].slots[dstB.slotIndex];
          accSlot.tileM = n.m;
          accSlot.tileN = n.n;
        } else if (dstB.argIndex ==
                       static_cast<int64_t>(fn.getNumArguments()) - 1 &&
                   dst.sizes.size() == 2) {
          n.kind = "store";
          n.m = dst.rootOffsets[0] / logicalTm;
          n.n = dst.rootOffsets[1] / logicalTn;
          n.rows = dst.sizes[0];
          n.cols = dst.sizes[1];
          if (srcB.channelId >= 0) {
            RuntimeSlot &accSlot =
                channels[srcB.channelId].slots[srcB.slotIndex];
            accSlot.tileM = n.m;
            accSlot.tileN = n.n;
            for (Id uid : accSlot.unlocatedTasks) {
              graph.nodes[uid].m = n.m;
              graph.nodes[uid].n = n.n;
            }
            accSlot.unlocatedTasks.clear();
          }
        }
      }
      if (auto pAttr = op->getAttrOfType<IntegerAttr>("aref.panel");
          pAttr && n.panel < 0)
        n.panel = pAttr.getInt();
      if (auto mAttr = op->getAttrOfType<IntegerAttr>("aref.m");
          mAttr && n.m < 0)
        n.m = mAttr.getInt();
      if (auto nAttr = op->getAttrOfType<IntegerAttr>("aref.n");
          nAttr && n.n < 0)
        n.n = nAttr.getInt();
      if (looksLikeGemm) {
        if (n.m < 0 && fullM > 0)
          n.m = 0;
        if (n.n < 0 && fullN > 0)
          n.n = 0;
        if (n.m >= 0 && n.rows == 0 && fullM > 0)
          n.rows = std::min(logicalTm, fullM - n.m * logicalTm);
        if (n.n >= 0 && n.cols == 0 && fullN > 0)
          n.cols = std::min(logicalTn, fullN - n.n * logicalTn);
        if ((n.kind == "load_a" || n.kind == "load_b") && n.panel < 0)
          n.panel = inferredPanels[{n.kind, n.m, n.n}]++;
      }
    } else {
      auto exec = cast<ExecuteOp>(op);
      n.kind = "execute";
      int64_t totalWork = 0;
      // Evaluate any local pure constants/views inside ExecuteOp body and
      // inspect Linalg payloads.
      DenseMap<Value, int64_t> bodyScalars = st.scalars;
      DenseMap<Value, RuntimeView> bodyViews = st.views;
      for (Operation &inner : exec.getBody().front()) {
        if (auto linalgOp = dyn_cast<linalg::LinalgOp>(inner)) {
          for (Value operand : inner.getOperands()) {
            if (isa<BaseMemRefType>(operand.getType())) {
              if (!bodyViews.count(operand))
                return exec.emitOpError("unknown memref in ARef execute body");
              localViews[operand] = bodyViews[operand];
            } else if (bodyScalars.count(operand)) {
              localScalars[operand] = bodyScalars[operand];
            }
          }
          if (auto dot = dyn_cast<linalg::MatmulOp>(inner)) {
            const RuntimeView &va = bodyViews[dot.getInputs()[0]];
            const RuntimeView &vb = bodyViews[dot.getInputs()[1]];
            const RuntimeView &vc = bodyViews[dot.getOutputs()[0]];
            if (va.sizes.size() != 2 || vb.sizes.size() != 2 ||
                vc.sizes.size() != 2 || va.sizes[0] != vc.sizes[0] ||
                va.sizes[1] != vb.sizes[0] || vb.sizes[1] != vc.sizes[1])
              return dot.emitOpError("incompatible runtime matmul dimensions");
            n.kind = "matmul";
            n.rows = vc.sizes[0];
            n.cols = vc.sizes[1];
            n.width = va.sizes[1];
            int64_t w = 0;
            if (llvm::MulOverflow(n.rows, n.cols, w) ||
                llvm::MulOverflow(w, n.width, w) ||
                llvm::AddOverflow(totalWork, w, totalWork))
              return dot.emitOpError("ARef matrix work overflow");
            const BackingStorage &ba = backings[va.backingId];
            const BackingStorage &bb = backings[vb.backingId];
            if (ba.channelId >= 0) {
              const RuntimeSlot &sa =
                  channels[ba.channelId].slots[ba.slotIndex];
              n.inputA = sa.lastProducerTask;
              if (n.inputA >= 0) {
                n.m = graph.nodes[n.inputA].m;
                n.k = graph.nodes[n.inputA].k;
                n.panel = graph.nodes[n.inputA].panel;
              }
            }
            if (bb.channelId >= 0) {
              const RuntimeSlot &sb =
                  channels[bb.channelId].slots[bb.slotIndex];
              n.inputB = sb.lastProducerTask;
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
          } else if (auto fill = dyn_cast<linalg::FillOp>(inner)) {
            const RuntimeView &vc = bodyViews[fill.getOutputs()[0]];
            if (looksLikeGemm)
              n.kind = "zero";
            n.rows = vc.sizes.size() >= 1 ? vc.sizes[0] : 1;
            n.cols = vc.sizes.size() >= 2 ? vc.sizes[1] : 1;
            const BackingStorage &bc = backings[vc.backingId];
            if (bc.channelId >= 0) {
              const RuntimeSlot &sc =
                  channels[bc.channelId].slots[bc.slotIndex];
              if (sc.tileM >= 0) {
                n.m = sc.tileM;
                n.n = sc.tileN;
              }
            }
            int64_t elems = 1;
            for (int64_t s : vc.sizes)
              if (llvm::MulOverflow(elems, s, elems))
                return fill.emitOpError("ARef fill work overflow");
            int64_t w = elems * (looksLikeGemm ? 4 : 1);
            totalWork += w;
          } else {
            Value outBuf = linalgOp.getDpsInits().front();
            const RuntimeView &vc = bodyViews[outBuf];
            if (looksLikeGemm)
              n.kind = "relu";
            n.rows = vc.sizes.size() >= 1 ? vc.sizes[0] : 1;
            n.cols = vc.sizes.size() >= 2 ? vc.sizes[1] : 1;
            const BackingStorage &bc = backings[vc.backingId];
            if (bc.channelId >= 0) {
              const RuntimeSlot &sc =
                  channels[bc.channelId].slots[bc.slotIndex];
              if (sc.tileM >= 0) {
                n.m = sc.tileM;
                n.n = sc.tileN;
              }
            }
            int64_t elems = 1;
            for (int64_t s : vc.sizes)
              if (llvm::MulOverflow(elems, s, elems))
                return inner.emitOpError("ARef execute work overflow");
            totalWork += elems;
          }
        } else if (failed(evalPureOp(&inner, bodyScalars, bodyViews))) {
          return failure();
        }
      }
      n.work = totalWork;
      if (auto pAttr = op->getAttrOfType<IntegerAttr>("aref.panel");
          pAttr && n.panel < 0)
        n.panel = pAttr.getInt();
      if (auto mAttr = op->getAttrOfType<IntegerAttr>("aref.m");
          mAttr && n.m < 0)
        n.m = mAttr.getInt();
      if (auto nAttr = op->getAttrOfType<IntegerAttr>("aref.n");
          nAttr && n.n < 0)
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
        if ((n.kind == "load_a" || n.kind == "load_b") && n.panel < 0)
          n.panel = inferredPanels[{n.kind, n.m, n.n}]++;
      }
    }

    // Collect concrete read/write RuntimeViews for channel view coverage and
    // cross-stream happens-before memory hazard verification.
    SmallVector<std::pair<RuntimeView, bool>> taskAccesses;
    if (auto copy = dyn_cast<CopyOp>(op)) {
      taskAccesses.push_back({localViews.at(copy.getSource()), false});
      taskAccesses.push_back({localViews.at(copy.getTarget()), true});
    } else {
      auto exec = cast<ExecuteOp>(op);
      for (Operation &inner : exec.getBody().front()) {
        if (auto linalgOp = dyn_cast<linalg::LinalgOp>(inner)) {
          for (Value in : linalgOp.getDpsInputs())
            if (isa<BaseMemRefType>(in.getType()))
              taskAccesses.push_back({localViews.at(in), false});
          for (Value out : linalgOp.getDpsInits())
            if (isa<BaseMemRefType>(out.getType()))
              taskAccesses.push_back({localViews.at(out), true});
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
      for (LeaseRecord *lr : usedLeases) {
        if (lr->kind == LeaseKind::Write || lr->kind == LeaseKind::Modify) {
          channels[lr->channelId].slots[lr->slot].unlocatedTasks.push_back(tid);
        }
      }
    }

    auto viewContainedIn = [](const RuntimeView &sub,
                              const RuntimeView &sup) -> bool {
      if (sub.backingId != sup.backingId ||
          sub.unitStepFromRoot != sup.unitStepFromRoot ||
          !sub.unitStepFromRoot || sub.transposedRoot != sup.transposedRoot ||
          sub.rootOffsets.size() != sup.rootOffsets.size())
        return sub.offset == sup.offset && sub.sizes == sup.sizes &&
               sub.strides == sup.strides;
      for (size_t d = 0; d < sub.sizes.size(); ++d) {
        if (sub.sizes[d] == 0)
          return true;
        if (sub.rootOffsets[d] < sup.rootOffsets[d] ||
            sub.rootOffsets[d] + sub.sizes[d] >
                sup.rootOffsets[d] + sup.sizes[d])
          return false;
      }
      return true;
    };

    for (const auto &[v, isWrite] : taskAccesses) {
      const BackingStorage &bs = backings[v.backingId];
      if (bs.channelId >= 0) {
        RuntimeSlot &s = channels[bs.channelId].slots[bs.slotIndex];
        if (isWrite) {
          s.publishedRegions.push_back(v);
        } else if (!llvm::any_of(s.publishedRegions, [&](const RuntimeView &w) {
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
            } else if (v.unitStepFromRoot && prev.view.unitStepFromRoot &&
                       v.transposedRoot == prev.view.transposedRoot &&
                       v.rootOffsets.size() == prev.view.rootOffsets.size()) {
              for (size_t d = 0; d < v.sizes.size(); ++d) {
                if (v.rootOffsets[d] + v.sizes[d] <= prev.view.rootOffsets[d] ||
                    prev.view.rootOffsets[d] + prev.view.sizes[d] <=
                        v.rootOffsets[d]) {
                  disjoint = true;
                  break;
                }
              }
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
            // Also check existing grid entries of the same backingId if this
            // access is non-2D/transposed/potential-alias.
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

    for (LeaseRecord *lr : usedLeases) {
      lr->taskUses.push_back(tid);
      if (lr->kind == LeaseKind::Write) {
        RuntimeSlot &s = channels[lr->channelId].slots[lr->slot];
        s.lastProducerTask = tid;
      }
    }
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
        st.tokens[hwOp->getResult(0)] = tid;
        st.fifo.push_back(tid);
        ++st.inflight;
        ++admitted;
        ++f.it;
        // Immediately drain any non-blocking `*.exit` callbacks attached to
        // this task so publication/release triggers on completion.
        bool postProg = false, postHw = false;
        if (failed(stepZeroCost(st, eng.r, /*allowGates=*/false, postProg,
                                postHw)))
          return failure();
      }
    }
    return success();
  }

  // Strictly in-order FIFO head-of-line execution! Only `st.fifo.front()` is
  // ever inspected.
  LogicalResult issueEngineHeads(const std::string &resName, EngineState &eng) {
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
        Id head = st.fifo.front(); // STRICT IN-ORDER: queue index 0 ONLY!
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

    if (auto copy = dyn_cast<CopyOp>(op)) {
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

    auto exec = cast<ExecuteOp>(op);
    DenseSet<Value> lockedReadVals, lockedWriteVals;
    for (Operation &inner : exec.getBody().front()) {
      auto linalgOp = dyn_cast<linalg::LinalgOp>(inner);
      if (!linalgOp)
        continue;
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
    }

    // Maintain working copies per output view so multi-Linalg bodies chain.
    DenseMap<Value, std::vector<uint8_t>> working;
    auto loadView = [&](Value val) -> std::vector<uint8_t> {
      if (working.count(val))
        return working[val];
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

    for (Operation &inner : exec.getBody().front()) {
      if (auto fill = dyn_cast<linalg::FillOp>(inner)) {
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
        working[outVal] = std::move(buf);
      } else if (auto dot = dyn_cast<linalg::MatmulOp>(inner)) {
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
              int64_t lhs =
                  readScalarInt(aBuf.data() + static_cast<size_t>(r * K + k) *
                                                  va.elementBytes,
                                va.elementBytes, isSigned);
              int64_t rhs =
                  readScalarInt(bBuf.data() + static_cast<size_t>(k * N + c) *
                                                  vb.elementBytes,
                                vb.elementBytes, isSigned);
              // Wrapping modular i32 accumulation semantics.
              acc = static_cast<int32_t>(
                  static_cast<uint32_t>(acc) +
                  static_cast<uint32_t>(static_cast<int32_t>(lhs * rhs)));
            }
            writeScalarInt(cBuf.data() +
                               static_cast<size_t>(r * N + c) * vc.elementBytes,
                           vc.elementBytes, acc);
          }
        }
        working[cVal] = std::move(cBuf);
      } else if (auto gen = dyn_cast<linalg::GenericOp>(inner)) {
        if (gen.getOutputs().size() != 1 ||
            !llvm::all_of(gen.getIteratorTypesArray(),
                          [](utils::IteratorType t) {
                            return t == utils::IteratorType::parallel;
                          }))
          return gen.emitOpError("functional ARef simulator supports "
                                 "elementwise parallel generics");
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
              elemEnv[bArg] = readScalarInt(opBufs[argIdx].data() +
                                                static_cast<size_t>(linear) *
                                                    opBytes[argIdx],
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
        working[outVal] = std::move(outBuf);
      }
    }

    for (auto &[val, buf] : working) {
      state.writes.push_back(StagedWrite{views.at(val), std::move(buf)});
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
    if (!events.empty() || !pendingCallbacks.empty())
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
    if (isa<CopyOp, ExecuteOp>(op))
      return st.capacity(r) > 0;
    if (auto waitOp = dyn_cast<WaitOp>(op)) {
      return llvm::all_of(waitOp.getTokens(), [&](Value tok) {
        Id tid = st.tokens.count(tok) ? st.tokens.lookup(tok) : -1;
        return isTaskDone(tid);
      });
    }
    auto evalConstOrScalar = [&](Value v, int64_t &out) -> bool {
      if (auto c = getConstantIntValue(v)) {
        out = *c;
        return true;
      }
      auto it = st.scalars.find(v);
      if (it == st.scalars.end())
        return false;
      out = it->second;
      return true;
    };
    if (auto put = dyn_cast<PutEnterOp>(op)) {
      if (!st.capacity(r))
        return false;
      int64_t slot = 0;
      if (!evalConstOrScalar(put.getSlot(), slot))
        return true;
      const RuntimeChannel &ch = channels[channelMap.lookup(put.getRef())];
      if (slot < 0 || slot >= ch.depth)
        return true; // let stepZeroCost emit the bounds error
      return ch.slots[slot].state == RuntimeSlot::Empty;
    }
    if (auto mod = dyn_cast<ModifyEnterOp>(op)) {
      if (!st.capacity(r))
        return false;
      int64_t slot = 0, fromGen = 0;
      if (!evalConstOrScalar(mod.getSlot(), slot) ||
          !evalConstOrScalar(mod.getFromGeneration(), fromGen))
        return true;
      const RuntimeChannel &ch = channels[channelMap.lookup(mod.getRef())];
      if (slot < 0 || slot >= ch.depth)
        return true;
      const RuntimeSlot &s = ch.slots[slot];
      return s.generation > fromGen ||
             (s.generation == fromGen && s.state != RuntimeSlot::Empty &&
              s.state != RuntimeSlot::Producing);
    }
    if (auto get = dyn_cast<GetEnterOp>(op)) {
      if (!st.capacity(r))
        return false;
      int64_t slot = 0, gen = 0;
      if (!evalConstOrScalar(get.getSlot(), slot) ||
          !evalConstOrScalar(get.getGeneration(), gen))
        return true;
      const RuntimeChannel &ch = channels[channelMap.lookup(get.getRef())];
      if (slot < 0 || slot >= ch.depth)
        return true;
      const RuntimeSlot &s = ch.slots[slot];
      return s.generation > gen ||
             (s.generation == gen && s.state != RuntimeSlot::Empty &&
              s.state != RuntimeSlot::Producing);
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
                isa<CopyOp, ExecuteOp, PutEnterOp, ModifyEnterOp, GetEnterOp>(
                    op))
              add(st.inflight == eng.r.maxInflight ? ".inflight" : ".fifo");
            else if (isa<PutEnterOp, ModifyEnterOp, GetEnterOp>(op))
              add(".buffer");
            else if (isa<WaitOp>(op))
              add(".dependency");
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
    // Compute post-facto critical path & throughput bound on observed DAG.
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
          size_t cIdx = gemmSpec->zero ? (tensors.size() - 1)
                                       : (gemmSpec->inplace ? 2 : 2);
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
    // Empty output GEMMs have no memory effects or program block.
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
  if (failed(parseMachineAttr(program, program.getMachine(), embedded)))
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
