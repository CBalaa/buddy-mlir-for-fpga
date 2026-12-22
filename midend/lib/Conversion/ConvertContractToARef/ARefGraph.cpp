//===- ARefGraph.cpp - Instantiate ARef task and channel dependencies -----===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "ARef/ARef.h"
#include "Analysis/ARefGemm.h"
#include "Analysis/ARefSchedule.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <optional>

using namespace mlir;
namespace buddy::aref {
namespace {
using Id = int64_t;
using Ids = std::vector<Id>;
constexpr Id maxNodes = 1000000;

Value root(Value value) {
  while (auto view = value.getDefiningOp<ViewLikeOpInterface>())
    value = view.getViewSource();
  return value;
}

// A verified ARef graph need not be GEMM. Only the proven GEMM subset can
// be partitioned into independent output slices, with disjoint private
// accumulators and external inputs snapshotted by the execution ABI.
std::optional<GemmSpec> recognize(func::FuncOp fn) {
  if (fn.getNumArguments() != 3 && fn.getNumArguments() != 4)
    return std::nullopt;
  ScopedDiagnosticHandler ignore(fn.getContext(),
                                 [](Diagnostic &) { return success(); });
  auto spec = analyzeGemm(fn);
  if (failed(spec))
    return std::nullopt;
  // K range boundaries may only cut between complete panel protocols.
  // A handwritten channel can legally span dots or protect the accumulator.
  // Schedule that graph as written, without splitting its leases.
  DenseMap<Value, Id> panelOf;
  Id current = 0;
  auto check = fn.walk([&](Operation *op) {
    if (auto put = dyn_cast<PutEnterOp>(op)) {
      if (!panelOf.try_emplace(put.getRef(), current).second)
        return WalkResult::interrupt();
    } else if (auto copy = dyn_cast<CopyOp>(op)) {
      Value src = root(copy.getSource());
      bool panel = src == fn.getArgument(0) || src == fn.getArgument(1);
      unsigned writers = 0;
      for (Value dep : copy.getDeps()) {
        if (auto writer = dep.getDefiningOp<PutEnterOp>()) {
          if (panelOf.lookup(writer.getRef()) != current)
            return WalkResult::interrupt();
          ++writers;
        } else if (isa<LeaseType>(dep.getType())) {
          return WalkResult::interrupt();
        }
      }
      if (writers != unsigned(panel))
        return WalkResult::interrupt();
    } else if (auto exec = dyn_cast<ExecuteOp>(op)) {
      bool dot = isa<linalg::MatmulOp>(exec.getBody().front().front());
      for (Value dep : exec.getDeps()) {
        if (!isa<LeaseType>(dep.getType()))
          continue;
        auto reader = dep.getDefiningOp<GetEnterOp>();
        if (!dot || !reader || panelOf.lookup(reader.getRef()) != current)
          return WalkResult::interrupt();
      }
      if (dot)
        ++current;
    }
    return WalkResult::advance();
  });
  if (check.wasInterrupted())
    return std::nullopt;
  return *spec;
}

struct Slot {
  Id generation = -1;
  Ids releases;
};

// Each SSA value denotes one node per active output tile. A value shared
// across tiles maps several lanes to a single node. This preserves explicit
// ARef deps, including a carried token on a shared scratch allocation, even
// when several iterations can otherwise be issued independently.
class Builder {
  func::FuncOp fn;
  const ScheduleOptions &options;
  Graph &graph;
  GraphRange range;
  std::optional<GemmSpec> gemm;
  DenseMap<Operation *, Id> sources;
  // A combined channel needs two different slot lifetimes if only one
  // operand is shared. Keep both parts of a lease until the joint release.
  using Values = DenseMap<Value, Ids>;
  Values defs, sharedDefs;
  DenseMap<Id, Id> previousOutput;
  Ids terminalStores;
  Id window = 1, iterations = 0;
  Id laneSlot(Id lane) const { return (tile + lane) % window; }

  std::map<std::string, Slot> slots;
  DenseMap<Id, Ids> priorDots;
  Id depth, inner = 1, tile = 0, lanes = 1, panel = 0, k = 0;
  Id barrier = -1, nextReader = 0;
  Ids inputA, inputB;
  bool nm;

  Id endPanel() const { return range.firstPanel + range.panelCount; }
  bool selected() const {
    return !gemm || (panel >= range.firstPanel && panel < endPanel());
  }

  StringRef kind(Operation *op) {
    if (auto copy = dyn_cast<CopyOp>(op)) {
      if (!gemm)
        return "copy";
      Value src = root(copy.getSource());
      if (src == fn.getArgument(0))
        return "load_a";
      if (src == fn.getArgument(1))
        return "load_b";
      return src == fn.getArgument(2) ? "load_c" : "store";
    }
    auto &body = cast<ExecuteOp>(op).getBody().front().front();
    if (isa<linalg::MatmulOp>(body))
      return "matmul";
    if (!gemm)
      return "execute";
    return isa<linalg::FillOp>(body) ? "zero" : "relu";
  }

  bool share(Operation *op) {
    return gemm && inner > 1 && lanes > 1 && options.reuse && isa<CopyOp>(op) &&
           kind(op) == (nm ? "load_b" : "load_a");
  }

  Node makeNode(StringRef name, Id lane) {
    Node node;
    node.kind = name.str();
    if (gemm) {
      Id outerId = (tile + lane) / inner;
      Id innerId = (tile + lane) % inner;
      node.m = nm ? innerId : outerId;
      node.n = nm ? outerId : innerId;
      node.rows = std::min(options.tm, gemm->m - node.m * options.tm);
      node.cols = std::min(options.tn, gemm->n - node.n * options.tn);
    }
    return node;
  }

  // The rolling output window is independent of reuse groups. In particular,
  // crossing an M/N stripe boundary does not drain the other active tiles.
  void admit(Node &node, Id lane) {
    auto it = previousOutput.find(laneSlot(lane));
    if (it != previousOutput.end())
      node.deps.push_back(it->second);
  }

  Id add(Node node) {
    if (barrier >= 0)
      node.deps.push_back(barrier);
    llvm::sort(node.deps);
    node.deps.erase(std::unique(node.deps.begin(), node.deps.end()),
                    node.deps.end());
    Id id = graph.nodes.size();
    graph.nodes.push_back(std::move(node));
    if (options.pipeline == "serial" && !graph.nodes[id].resource.empty())
      barrier = id;
    return id;
  }

  void depends(Node &node, ValueRange values, Id lane, bool shared = false) {
    for (Value value : values) {
      auto addDeps = [&](const Values &values) {
        auto it = values.find(value);
        // A chunk boundary consumes already joined work.
        if (it == values.end())
          return;
        if (shared)
          llvm::append_range(node.deps, it->second);
        else
          node.deps.push_back(it->second[lane]);
      };
      // A writer uses only the half it produces. A reader, or a direct use
      // of the publication token, must join both halves of the generation.
      if (value.getDefiningOp<PutEnterOp>() && sharedDefs.count(value))
        addDeps(shared ? sharedDefs : defs);
      else {
        addDeps(defs);
        addDeps(sharedDefs);
      }
    }
  }

  LogicalResult reserve(PutEnterOp put, Id iteration, Values &values,
                        bool shared) {
    auto create = put.getRef().getDefiningOp<CreateOp>();
    Id count = create.getReaders();
    if (shared && llvm::MulOverflow(count, lanes, count))
      return put.emitError("ARef reader count overflow");
    Ids &result = values[put.getLease()];
    result.clear();
    Id version = getConstantIntValue(put.getGeneration()).value_or(iteration);
    for (Id lane = 0; lane < (shared ? 1 : lanes); ++lane) {
      Node node = makeNode("reserve", lane);
      node.source = sources[create];
      Id slot = (gemm ? panel : iteration) % depth;
      node.buffer = "ch" + std::to_string(node.source) + "." +
                    std::to_string(laneSlot(lane)) + "." + std::to_string(slot);
      if (&values == &sharedDefs)
        node.buffer += ".shared";
      admit(node, lane);
      Slot &state = slots[node.buffer];
      if (state.generation == INT64_MAX)
        return put.emitError("ARef generation overflow");
      node.generation = std::max(version, state.generation + 1);
      state.generation = node.generation;
      node.readers = count;
      llvm::append_range(node.deps, state.releases);
      state.releases.clear();
      if (gemm) {
        node.panel = panel;
        node.k = k;
        // An unrolled panel or a static tail can have a distinct create op.
        // Limit prefetch distance across those source boundaries as well.
        auto it = priorDots.find(slot);
        if (it != priorDots.end()) {
          if (shared)
            llvm::append_range(node.deps, it->second);
          else
            node.deps.push_back(it->second[lane]);
        }
      }
      result.push_back(add(std::move(node)));
    }
    if (shared)
      result.resize(lanes, result.front());
    return success();
  }

  LogicalResult reserve(PutEnterOp put, Id iteration) {
    bool shared = false, local = false;
    for (auto *user : put.getLease().getUsers()) {
      if (!isa<CopyOp>(user))
        continue;
      if (share(user))
        shared = true;
      else
        local = true;
    }
    if (shared && local && failed(reserve(put, iteration, sharedDefs, true)))
      return failure();
    return reserve(put, iteration, defs, shared && !local);
  }

  void transition(Values &values, StringRef name, Value from, Value to,
                  ValueRange tokens) {
    auto it = values.find(from);
    if (it == values.end())
      return;
    const Ids &src = it->second;
    bool shared = name == "publish" && lanes > 1 && src[0] == src[1];
    Ids result;
    for (Id lane = 0; lane < (shared ? 1 : lanes); ++lane) {
      const Node &parent = graph.nodes[src[lane]];
      Node node = makeNode(name, lane);
      node.source = name == "acquire" ? nextReader++ : parent.source;
      node.panel = parent.panel;
      node.k = parent.k;
      node.buffer = parent.buffer;
      node.generation = parent.generation;
      node.readers = parent.readers;
      node.deps.push_back(src[lane]);
      if (name == "publish" && &values == &sharedDefs) {
        // The shared part becomes available as soon as its producer is
        // complete. The private publication retains all original dependencies
        // for this tile, including any additional explicit wait conditions.
        for (auto *user : from.getUsers())
          if (share(user))
            node.deps.push_back(defs.find(user->getResult(0))->second.front());
      } else {
        depends(node, tokens, lane, shared);
      }
      if (name == "release")
        slots[node.buffer].releases.push_back(graph.nodes.size());
      result.push_back(add(std::move(node)));
    }
    if (shared)
      result.resize(lanes, result.front());
    if (to)
      values[to] = std::move(result);
  }

  void transition(StringRef name, Value from, Value to, ValueRange tokens) {
    transition(sharedDefs, name, from, to, tokens);
    transition(defs, name, from, to, tokens);
  }

  LogicalResult task(Operation *op) {
    StringRef name = kind(op);
    bool dot = name == "matmul";
    bool input = name == "load_a" || name == "load_b";
    Id width = 0;
    if (gemm && (input || dot)) {
      Value memref =
          input ? op->getOperand(1)
                : cast<ExecuteOp>(op).getBody().front().front().getOperand(0);
      width = cast<MemRefType>(memref.getType())
                  .getDimSize(name == "load_b" ? 0 : 1);
    }
    if (gemm && ((input || dot) ? !selected()
                 : (name == "zero" || name == "load_c")
                     ? range.firstPanel != 0
                     : endPanel() != graph.panelCount)) {
      if (dot) {
        ++panel;
        k += width;
      }
      return success();
    }

    bool shared = share(op);
    Ids result;
    for (Id lane = 0; lane < (shared ? 1 : lanes); ++lane) {
      Node node = makeNode(name, lane);
      node.source = sources[op];
      admit(node, lane);
      node.resource = dot                                     ? "matrix"
                      : (name == "execute" || name == "relu") ? "vector"
                                                              : "copy";
      if (auto copy = dyn_cast<CopyOp>(op))
        depends(node, copy.getDeps(), lane, shared);
      else
        depends(node, cast<ExecuteOp>(op).getDeps(), lane);

      if (gemm) {
        if (dot || input) {
          node.panel = panel;
          node.k = k;
          node.width = width;
        }
        if (dot) {
          if (inputA.empty() || inputB.empty())
            return op->emitError("ARef dot lacks input panel loads");
          node.inputA = inputA[lane];
          node.inputB = inputB[lane];
          if (llvm::MulOverflow(node.rows, node.cols, node.work) ||
              llvm::MulOverflow(node.work, width, node.work))
            return op->emitError("ARef matrix work overflow");
        } else if (input) {
          if (llvm::MulOverflow(width, name == "load_a" ? node.rows : node.cols,
                                node.work))
            return op->emitError("ARef input size overflow");
        } else {
          if (llvm::MulOverflow(node.rows, node.cols, node.work) ||
              llvm::MulOverflow(node.work, Id(name == "relu" ? 1 : 4),
                                node.work))
            return op->emitError("ARef output size overflow");
        }
      } else {
        Value output;
        if (auto copy = dyn_cast<CopyOp>(op))
          output = copy.getTarget();
        else {
          auto body = cast<linalg::LinalgOp>(
              cast<ExecuteOp>(op).getBody().front().front());
          if (!body.getDpsInits().empty())
            output = body.getDpsInits().front();
        }
        auto type =
            output ? dyn_cast<MemRefType>(output.getType()) : MemRefType();
        node.work = 1;
        if (type && type.hasStaticShape()) {
          for (Id extent : type.getShape())
            if (llvm::MulOverflow(node.work, extent, node.work))
              return op->emitError("ARef work overflow");
          if (isa<CopyOp>(op) && type.getElementType().isIntOrFloat() &&
              llvm::MulOverflow(
                  node.work,
                  Id(llvm::divideCeil(type.getElementTypeBitWidth(), 8)),
                  node.work))
            return op->emitError("ARef copy size overflow");
        }
      }
      result.push_back(add(std::move(node)));
    }
    if (shared)
      result.resize(lanes, result.front());
    if (name == "load_a")
      inputA = result;
    if (name == "load_b")
      inputB = result;
    if (name == "store" || (gemm && dot && endPanel() != graph.panelCount &&
                            panel + 1 == endPanel())) {
      for (Id lane = 0; lane < lanes; ++lane)
        previousOutput[laneSlot(lane)] = result[lane];
    }
    if (gemm && dot) {
      priorDots[panel % depth] = result;
      ++panel;
      k += width;
    }
    defs[op->getResult(0)] = std::move(result);
    return success();
  }

  LogicalResult loop(scf::ForOp loop) {
    auto lb = getConstantIntValue(loop.getLowerBound());
    auto ub = getConstantIntValue(loop.getUpperBound());
    auto step = getConstantIntValue(loop.getStep());
    Id span;
    if (!lb || !ub || !step || *step <= 0 ||
        llvm::SubOverflow(*ub, *lb, span) ||
        (loop.getUnsignedCmp() && (*lb < 0 || *ub < 0)))
      return loop.emitError("ARef scheduling requires static loop bounds");
    Id count = span > 0 ? llvm::divideCeil(span, *step) : 0;
    Id first = 0, end = count;
    if (gemm) {
      // A verified GEMM loop has one full-width panel per iteration.
      first = std::clamp(range.firstPanel - panel, Id(0), count);
      end = std::clamp(endPanel() - panel, Id(0), count);
      panel += first;
      k += first * *step;
    }
    if (end - first > maxNodes - iterations)
      return loop.emitError(
          "ARef scheduling range exceeds the iteration limit");
    iterations += end - first;
    Value chain = loop.getInitArgs()[0];
    for (Id i = first; i < end; ++i) {
      if (defs.count(chain))
        defs[loop.getRegionIterArg(0)] = defs.lookup(chain);
      if (failed(block(*loop.getBody(), i)))
        return failure();
      chain = loop.getBody()->getTerminator()->getOperand(0);
    }
    if (defs.count(chain))
      defs[loop.getResult(0)] = defs.lookup(chain);
    if (gemm) {
      panel += count - end;
      k += (count - end) * *step;
    }
    return success();
  }

  LogicalResult block(Block &body, Id iteration = 0) {
    for (Operation &op : body) {
      if (Id(graph.nodes.size()) > maxNodes - 2 * lanes)
        return op.emitError(
            "ARef graph exceeds 1000000 nodes; use a smaller schedule range");
      if (auto put = dyn_cast<PutEnterOp>(op)) {
        if (selected() && failed(reserve(put, iteration)))
          return failure();
      } else if (auto pub = dyn_cast<PutExitOp>(op)) {
        transition("publish", pub.getLease(), pub.getReady(), pub.getDone());
      } else if (auto get = dyn_cast<GetEnterOp>(op)) {
        transition("acquire", get.getReady(), get.getLease(), {});
      } else if (auto ret = dyn_cast<GetExitOp>(op)) {
        transition("release", ret.getLease(), {}, ret.getDone());
      } else if (isa<CopyOp, ExecuteOp>(op)) {
        if (failed(task(&op)))
          return failure();
      } else if (auto wait = dyn_cast<AwaitOp>(op)) {
        Node node;
        node.kind = "await";
        depends(node, wait.getTokens(), 0, true);
        // The terminal await is for the original whole output, so join the
        // refined stores once at function exit. Other waits stay in place.
        auto store = wait.getTokens().size() == 1
                         ? wait.getTokens().front().getDefiningOp<CopyOp>()
                         : CopyOp();
        if (gemm && store && kind(store) == "store")
          llvm::append_range(terminalStores, node.deps);
        else if (!node.deps.empty())
          barrier = add(std::move(node));
      } else if (auto forOp = dyn_cast<scf::ForOp>(op)) {
        if (failed(loop(forOp)))
          return failure();
      }
      // A deferred free registers a callback. Verification proved coverage
      // of all accesses. It cannot block a later independent submission.
    }
    return success();
  }

public:
  Builder(func::FuncOp fn, const ScheduleOptions &options, Graph &graph,
          GraphRange range)
      : fn(fn), options(options), graph(graph), range(range),
        gemm(recognize(fn)),
        depth(options.pipeline == "serial" || options.pipeline == "inter"
                  ? 1
                  : options.depth),
        nm(options.order == "nm") {}

  LogicalResult run() {
    graph = {};
    if (options.depth <= 0 || options.window <= 0 || options.tm <= 0 ||
        options.tn <= 0)
      return fn.emitError(
          "expected positive ARef tile and pipeline parameters");
    Id taskId = 0, channelId = 0;
    fn.walk([&](Operation *op) {
      if (isa<CopyOp, ExecuteOp>(op))
        sources[op] = taskId++;
      if (isa<CreateOp>(op))
        sources[op] = channelId++;
    });

    graph.tileCount = 1;
    if (gemm) {
      Id m = llvm::divideCeil(gemm->m, options.tm);
      Id n = llvm::divideCeil(gemm->n, options.tn);
      inner = nm ? m : n;
      if (llvm::MulOverflow(m, n, graph.tileCount))
        return fn.emitError("ARef output tile count overflow");
      fn.walk([&](ExecuteOp op) {
        if (!isa<linalg::MatmulOp>(op.getBody().front().front()))
          return;
        if (auto loop = dyn_cast<scf::ForOp>(op->getParentOp()))
          graph.panelCount += (*getConstantIntValue(loop.getUpperBound()) -
                               *getConstantIntValue(loop.getLowerBound())) /
                              *getConstantIntValue(loop.getStep());
        else
          ++graph.panelCount;
      });
    }
    auto validRange = [](Id first, Id &count, Id total) {
      if (first < 0 || first > total)
        return false;
      if (count == -1)
        count = total - first;
      return count >= 0 && count <= total - first;
    };
    if (!validRange(range.firstTile, range.tileCount, graph.tileCount) ||
        !validRange(range.firstPanel, range.panelCount, graph.panelCount))
      return fn.emitError("invalid ARef graph range");
    if (!range.tileCount)
      return success();
    if (graph.panelCount && !range.panelCount)
      return fn.emitError("empty ARef panel range");
    if (range.tileCount > maxNodes / std::max<Id>(1, range.panelCount))
      return fn.emitError(
          "ARef graph exceeds 1000000 nodes; use a smaller schedule range");

    window = options.pipeline == "serial" || options.pipeline == "intra"
                 ? 1
                 : options.window;
    Id end = range.firstTile + range.tileCount;
    for (tile = range.firstTile; tile < end; tile += lanes) {
      lanes = std::min(window, end - tile);
      if (options.reuse && inner > 1)
        lanes = std::min(lanes, inner - tile % inner);
      defs.clear();
      sharedDefs.clear();
      priorDots.clear();
      inputA.clear();
      inputB.clear();
      panel = k = 0;
      if (failed(block(fn.front())))
        return failure();
    }
    if (!terminalStores.empty()) {
      Node join;
      join.kind = "await";
      join.deps = std::move(terminalStores);
      add(std::move(join));
    }
    return success();
  }
};
} // namespace

LogicalResult buildGraph(func::FuncOp fn, const ScheduleOptions &options,
                         Graph &graph, GraphRange range) {
  return Builder(fn, options, graph, range).run();
}
} // namespace buddy::aref
