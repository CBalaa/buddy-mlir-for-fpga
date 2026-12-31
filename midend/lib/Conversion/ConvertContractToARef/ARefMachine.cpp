//===- ARefMachine.cpp - Strict in-order scheduler and stream replay ------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "Analysis/ARefMachine.h"
#include <algorithm>
#include <limits>
#include <queue>
#include <set>
#include <utility>

namespace buddy::aref {
namespace {
using Tick = int64_t;
using Id = int64_t;
constexpr Tick kNever = std::numeric_limits<Tick>::max();

Tick ceilDiv(Tick n, Tick d) { return n / d + (n % d != 0); }

struct Cost {
  Tick latency = 0, interval = 0;
};

struct Dependencies {
  std::vector<std::vector<Id>> users;
  std::vector<Id> indegree;
  std::vector<Cost> costs;
  std::vector<Tick> rank;
  std::vector<Id> fanout;
  Tick criticalPath = 0, throughputBound = 0;

  std::string analyze(const Graph &graph, const Machine &machine) {
    if (std::string err = machine.validate(); !err.empty())
      return err;

    Id count = static_cast<Id>(graph.nodes.size());
    users.assign(count, {});
    indegree.assign(count, 0);
    costs.assign(count, {});
    rank.assign(count, 0);
    fanout.assign(count, 0);

    std::map<std::string, Tick> service;
    std::vector<Id> roots;
    for (Id i = 0; i < count; ++i) {
      const Node &node = graph.nodes[i];
      for (Id dep : node.deps) {
        if (dep < 0 || dep >= count)
          return "invalid ARef task dependency";
        users[dep].push_back(i);
      }
      indegree[i] = static_cast<Id>(node.deps.size());
      if (indegree[i] == 0)
        roots.push_back(i);

      if (node.resource.empty())
        continue;
      auto it = machine.resources.find(node.resource);
      if (it == machine.resources.end())
        return "missing ARef resource: " + node.resource;
      const Resource &r = it->second;
      if (node.work < 0)
        return "negative ARef task work";
      Tick duration = r.rate ? ceilDiv(node.work, r.rate) : 0;
      if (duration >= kNever - r.latency)
        return "ARef task latency overflow";
      Cost c{r.latency + duration, std::max(duration, r.initiationInterval)};
      costs[i] = c;
      Tick &sum = service[node.resource];
      Tick occupied = std::min(c.interval, c.latency);
      if (sum > kNever - occupied)
        return "ARef resource demand overflow";
      sum += occupied;
    }

    for (const auto &[name, sum] : service) {
      const Resource &r = machine.resources.at(name);
      throughputBound = std::max(throughputBound, ceilDiv(sum, r.numUnits));
    }

    std::vector<Id> rem = indegree;
    std::vector<Id> topo = roots;
    for (size_t j = 0; j < topo.size(); ++j) {
      for (Id next : users[topo[j]])
        if (!--rem[next])
          topo.push_back(next);
    }
    if (topo.size() != graph.nodes.size())
      return "deadlock: cycle in ARef task or buffer dependencies";

    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
      Id i = *it;
      Id hwFanout = !graph.nodes[i].resource.empty() ? 1 : 0;
      for (Id next : users[i]) {
        rank[i] = std::max(rank[i], rank[next]);
        hwFanout += fanout[next];
      }
      if (rank[i] >= kNever - costs[i].latency)
        return "ARef critical path overflow";
      rank[i] += costs[i].latency;
      fanout[i] = std::min<Id>(hwFanout, 1000000);
      criticalPath = std::max(criticalPath, rank[i]);
    }
    return {};
  }
};

// Four-state logical slot tracker shared by static scheduling and replay.
struct SlotBuffer {
  enum State { Empty, Producing, Full, Consuming } state = Empty;
  Id generation = -1;
  Id expected = 0;
  Id remaining = 0;
  std::set<Id> acquired, activeReaders;

  // Check whether a state node can execute right now or has hit an illegal
  // state. Returns: 1 = ready now, 0 = blocked waiting, -1 = protocol error.
  int canApply(const Node &n, std::string &error) const {
    if (n.kind == "reserve") {
      if (n.readers < 1) {
        error = "invalid ARef reader count on reserve";
        return -1;
      }
      if (state != Empty) {
        if (n.generation <= generation) {
          error = "overwrite of a live or stale ARef generation";
          return -1;
        }
        return 0;
      }
      if (n.generation <= generation) {
        error = "overwrite of a live or stale ARef generation";
        return -1;
      }
      return 1;
    }
    if (n.kind == "modify_enter") {
      if (n.readers < 1 || n.generation <= n.fromGeneration) {
        error = "invalid ARef modify.enter generation or reader count";
        return -1;
      }
      if (generation > n.fromGeneration) {
        error = "stale ARef modify.enter generation";
        return -1;
      }
      if (generation < n.fromGeneration || state == Empty || state == Producing)
        return 0;
      if (state != Full || expected != 1 || remaining != 1 ||
          !activeReaders.empty()) {
        error = "modify.enter requires an exclusive Full single-reader slot";
        return -1;
      }
      return 1;
    }
    if (n.kind == "publish") {
      if (state != Producing || n.generation != generation) {
        error = "publication without matching Producing ARef writer";
        return -1;
      }
      return 1;
    }
    if (n.kind == "acquire") {
      if (generation > n.generation) {
        error = "stale ARef buffer generation on acquire";
        return -1;
      }
      if (generation < n.generation || state == Empty || state == Producing)
        return 0;
      if ((state != Full && state != Consuming) || remaining <= 0 ||
          acquired.count(n.source)) {
        error = "invalid ARef reader acquisition";
        return -1;
      }
      return 1;
    }
    if (n.kind == "release") {
      if (state != Consuming || n.generation != generation ||
          !activeReaders.count(n.source)) {
        error = "invalid ARef reader return";
        return -1;
      }
      return 1;
    }
    error = "unknown ARef buffer transition: " + n.kind;
    return -1;
  }

  std::string apply(const Node &n) {
    std::string error;
    int status = canApply(n, error);
    if (status < 0)
      return error;
    if (status == 0)
      return " premature ARef buffer transition";
    if (n.kind == "reserve") {
      generation = n.generation;
      expected = n.readers;
      remaining = n.readers;
      acquired.clear();
      activeReaders.clear();
      state = Producing;
    } else if (n.kind == "modify_enter") {
      generation = n.generation;
      expected = n.readers;
      remaining = n.readers;
      acquired.clear();
      activeReaders.clear();
      state = Producing;
    } else if (n.kind == "publish") {
      state = Full;
    } else if (n.kind == "acquire") {
      --remaining;
      acquired.insert(n.source);
      activeReaders.insert(n.source);
      state = Consuming;
    } else if (n.kind == "release") {
      activeReaders.erase(n.source);
      if (remaining == 0 && activeReaders.empty())
        state = Empty;
    }
    return {};
  }
};

struct IssuerQueue {
  std::vector<Id> stream;
  size_t cursor = 0;
  std::vector<Id> fifo;
  Id inflight = 0;

  bool hasMore() const { return cursor < stream.size(); }
  Id capacity(const Resource &r) const {
    return std::min(r.queueDepth - static_cast<Id>(fifo.size()),
                    r.maxInflight - inflight);
  }
};

struct ResourceEngine {
  const Resource &r;
  std::vector<IssuerQueue> issuers;
  std::vector<Tick> unitAvailable;
  std::vector<Tick> unitEnd;
  double busy = 0, service = 0;

  explicit ResourceEngine(const Resource &r)
      : r(r), issuers(r.getTotalIssuers()), unitAvailable(r.numUnits, 0),
        unitEnd(r.numUnits, 0) {}
};

// Replay strictly in-order issuer streams without reordering any stream.
struct OrderedReplay {
  const Graph &graph;
  const Machine &machine;
  const Dependencies &dag;
  Schedule &out;

  std::map<std::string, ResourceEngine> engines;
  std::map<std::string, SlotBuffer> buffers;
  std::vector<Id> pendingDeps;
  std::vector<bool> completed;
  std::vector<bool> inStream;

  using Event = std::pair<Tick, Id>;
  std::priority_queue<Event, std::vector<Event>, std::greater<Event>> events;
  Id sequence = 0;
  Tick now = 0;

  OrderedReplay(const Graph &g, const Machine &m, const Dependencies &d,
                Schedule &s)
      : graph(g), machine(m), dag(d), out(s), pendingDeps(d.indegree),
        completed(g.nodes.size(), false), inStream(g.nodes.size(), false) {
    for (const auto &[name, r] : machine.resources)
      engines.try_emplace(name, r);
  }

  void markCompleted(Id id) {
    if (completed[id])
      return;
    completed[id] = true;
    for (Id next : dag.users[id])
      --pendingDeps[next];
  }

  // Fire all zero-cost unstreamed state nodes (publish/release callbacks and
  // any unstreamed state transitions) and advance 0-cost PC gates when ready.
  std::string runZeroCostCallbacks(bool &progressed) {
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
      if (completed[i] || inStream[i] || !graph.nodes[i].resource.empty())
        continue;
      if (pendingDeps[i] != 0)
        continue;
      const Node &n = graph.nodes[i];
      if (!n.buffer.empty()) {
        std::string err;
        int status = buffers[n.buffer].canApply(n, err);
        if (status < 0)
          return err + ": " + n.buffer;
        if (status == 0)
          continue;
        err = buffers[n.buffer].apply(n);
        if (!err.empty())
          return err + ": " + n.buffer;
      }
      out.placements[i] = {-1, -1, now, now, now, now, sequence++, 0, 0};
      markCompleted(static_cast<Id>(i));
      progressed = true;
    }
    return {};
  }

  std::string retireCompletions() {
    while (!events.empty() && events.top().first == now) {
      Id i = events.top().second;
      events.pop();
      const Node &n = graph.nodes[i];
      ResourceEngine &eng = engines.at(n.resource);
      --eng.issuers[out.placements[i].issuer].inflight;
      markCompleted(i);
    }
    for (;;) {
      bool progressed = false;
      if (std::string err = runZeroCostCallbacks(progressed); !err.empty())
        return err;
      // Also drain trailing 0-cost state ops on issuers that have no hardware
      // task immediately behind them (e.g. terminal wait at stream end).
      for (auto &[resName, eng] : engines) {
        for (Id issIdx = 0; issIdx < static_cast<Id>(eng.issuers.size());
             ++issIdx) {
          IssuerQueue &q = eng.issuers[issIdx];
          while (q.hasMore()) {
            Id nextId = q.stream[q.cursor];
            const Node &n = graph.nodes[nextId];
            if (!n.resource.empty())
              break;
            if (pendingDeps[nextId] != 0)
              break;
            if (!n.buffer.empty()) {
              std::string err;
              int status = buffers[n.buffer].canApply(n, err);
              if (status < 0)
                return err + ": " + n.buffer;
              if (status == 0)
                break;
              // Only eagerly retire wait/callback ops here; reserve/acquire
              // before a hardware task execute during dispatch admission.
              if (n.kind == "reserve" || n.kind == "modify_enter" ||
                  n.kind == "acquire")
                break;
              err = buffers[n.buffer].apply(n);
              if (!err.empty())
                return err + ": " + n.buffer;
            }
            out.placements[nextId] = {issIdx, -1,         now, now, now,
                                      now,    sequence++, 0,   0};
            ++q.cursor;
            markCompleted(nextId);
            progressed = true;
          }
        }
      }
      if (!progressed)
        break;
    }
    return {};
  }

  std::string dispatchStream(const std::string &resName, ResourceEngine &eng) {
    for (Id issIdx = 0; issIdx < static_cast<Id>(eng.issuers.size());
         ++issIdx) {
      IssuerQueue &q = eng.issuers[issIdx];
      Id admitted = 0;
      while (admitted < eng.r.issueWidth && q.hasMore()) {
        Id id = q.stream[q.cursor];
        const Node &n = graph.nodes[id];
        if (n.resource.empty()) {
          if (pendingDeps[id] != 0)
            break;
          if (!n.buffer.empty()) {
            std::string err;
            int status = buffers[n.buffer].canApply(n, err);
            if (status < 0)
              return err + ": " + n.buffer;
            if (status == 0)
              break;
            // Do not lock a slot if the immediately following hardware task
            // cannot fit in this issuer's FIFO right now.
            if ((n.kind == "reserve" || n.kind == "modify_enter" ||
                 n.kind == "acquire") &&
                !q.capacity(eng.r))
              break;
            err = buffers[n.buffer].apply(n);
            if (!err.empty())
              return err + ": " + n.buffer;
          }
          out.placements[id] = {issIdx, -1,         now, now, now,
                                now,    sequence++, 0,   0};
          ++q.cursor;
          markCompleted(id);
          bool dummy = false;
          if (std::string err = runZeroCostCallbacks(dummy); !err.empty())
            return err;
          continue;
        }
        if (n.resource != resName)
          return "task assigned to mismatched resource stream";
        // Any reserve/modify_enter/acquire dependencies not explicitly placed
        // in stream must already be completed before admitting the task.
        bool missingGate = false;
        for (Id dep : n.deps) {
          if (graph.nodes[dep].resource.empty() && !completed[dep]) {
            missingGate = true;
            break;
          }
        }
        if (missingGate || !q.capacity(eng.r))
          break;
        ++q.cursor;
        q.fifo.push_back(id);
        ++q.inflight;
        ++admitted;
        Placement &p = out.placements[id];
        p.issuer = issIdx;
        p.dispatch = now;
        p.fifoDepth = static_cast<Id>(q.fifo.size());
        p.inflight = q.inflight;
      }
    }
    bool progressed = false;
    do {
      progressed = false;
      if (std::string err = runZeroCostCallbacks(progressed); !err.empty())
        return err;
    } while (progressed);
    return {};
  }

  // Strictly in-order FIFO head-of-line issue! Never inspect q.fifo[pos > 0].
  std::string issueHeads(ResourceEngine &eng) {
    std::vector<Id> issuedCount(eng.issuers.size(), 0);
    for (;;) {
      auto unitIt =
          std::min_element(eng.unitAvailable.begin(), eng.unitAvailable.end());
      if (unitIt == eng.unitAvailable.end() || *unitIt > now)
        break;
      // Deterministic arbitration across issuers sharing units: oldest ready
      // head-of-line dispatch wins, tie-breaking by lower issuer index.
      Id chosenIssuer = -1;
      Tick bestDispatch = kNever;
      for (Id issIdx = 0; issIdx < static_cast<Id>(eng.issuers.size());
           ++issIdx) {
        IssuerQueue &q = eng.issuers[issIdx];
        if (issuedCount[issIdx] >= eng.r.issueWidth || q.fifo.empty())
          continue;
        Id head = q.fifo.front(); // STRICT IN-ORDER: index 0 ONLY!
        if (pendingDeps[head] != 0)
          continue;
        Tick disp = out.placements[head].dispatch;
        if (disp < bestDispatch) {
          bestDispatch = disp;
          chosenIssuer = issIdx;
        }
      }
      if (chosenIssuer < 0)
        break;

      IssuerQueue &q = eng.issuers[chosenIssuer];
      Id task = q.fifo.front();
      q.fifo.erase(q.fifo.begin());
      ++issuedCount[chosenIssuer];

      Cost c = dag.costs[task];
      if (std::max(c.interval, c.latency) >= kNever - now)
        return "ARef simulation time overflow";
      Id unitIdx = static_cast<Id>(unitIt - eng.unitAvailable.begin());
      *unitIt = now + c.interval;

      Placement &p = out.placements[task];
      p.unit = unitIdx;
      p.issue = p.start = now;
      p.end = now + c.latency;
      p.sequence = sequence++;

      eng.busy +=
          std::max<Tick>(0, p.end - std::max(eng.unitEnd[unitIdx], p.start));
      eng.unitEnd[unitIdx] = std::max(eng.unitEnd[unitIdx], p.end);
      events.emplace(p.end, task);
    }
    return {};
  }

  bool canDispatchMoreNextTick() const {
    for (const auto &[resName, eng] : engines) {
      for (const IssuerQueue &q : eng.issuers) {
        if (!q.hasMore() || !q.capacity(eng.r))
          continue;
        Id nextId = q.stream[q.cursor];
        const Node &n = graph.nodes[nextId];
        if (n.resource.empty()) {
          if (pendingDeps[nextId] != 0)
            continue;
          if (!n.buffer.empty()) {
            std::string err;
            if (buffers.count(n.buffer)
                    ? buffers.at(n.buffer).canApply(n, err) <= 0
                    : SlotBuffer{}.canApply(n, err) <= 0)
              continue;
          }
          return true;
        }
        bool missingGate = false;
        for (Id dep : n.deps) {
          if (graph.nodes[dep].resource.empty() && !completed[dep]) {
            missingGate = true;
            break;
          }
        }
        if (!missingGate)
          return true;
      }
    }
    return false;
  }

  Tick nextTimestamp() const {
    Tick next = events.empty() ? kNever : events.top().first;
    if (canDispatchMoreNextTick())
      return now + 1;
    for (const auto &[resName, eng] : engines) {
      for (const IssuerQueue &q : eng.issuers) {
        if (q.fifo.empty() || pendingDeps[q.fifo.front()] != 0)
          continue;
        Tick unitReady = *std::min_element(eng.unitAvailable.begin(),
                                           eng.unitAvailable.end());
        next = std::min(next, std::max(unitReady, now + 1));
      }
    }
    return next;
  }

  void recordStalls(Tick elapsed) {
    for (auto &[resName, eng] : engines) {
      for (const IssuerQueue &q : eng.issuers) {
        auto add = [&](const char *reason) {
          Tick &counter = out.stalls[resName + reason];
          counter += std::min(elapsed, kNever - counter);
        };
        if (q.hasMore()) {
          Id nextId = q.stream[q.cursor];
          const Node &nextNode = graph.nodes[nextId];
          if (!q.capacity(eng.r)) {
            add(q.inflight == eng.r.maxInflight ? ".inflight" : ".fifo");
          } else if (nextNode.resource.empty()) {
            add(!nextNode.buffer.empty() ? ".buffer" : ".dependency");
          } else {
            bool bufferGate = false, depGate = false;
            for (Id dep : nextNode.deps) {
              if (graph.nodes[dep].resource.empty() && !completed[dep]) {
                if (!graph.nodes[dep].buffer.empty())
                  bufferGate = true;
                else
                  depGate = true;
              }
            }
            if (bufferGate)
              add(".buffer");
            else if (depGate)
              add(".dependency");
          }
        }
        if (q.fifo.empty())
          continue;
        Id head = q.fifo.front();
        if (pendingDeps[head] == 0) {
          if (*std::min_element(eng.unitAvailable.begin(),
                                eng.unitAvailable.end()) > now)
            add(".unit");
          continue;
        }
        bool bufferWait = false;
        for (Id dep : graph.nodes[head].deps) {
          if (!completed[dep] && !graph.nodes[dep].buffer.empty())
            bufferWait = true;
        }
        add(bufferWait ? ".buffer" : ".dependency");
      }
    }
  }

  std::string run(const std::map<std::pair<std::string, int64_t>,
                                 std::vector<int64_t>> &streams) {
    out = Schedule{};
    out.criticalPath = dag.criticalPath;
    out.throughputBound = dag.throughputBound;
    out.placements.resize(graph.nodes.size());
    out.streams = streams;

    for (const auto &[key, list] : streams) {
      const auto &[resName, issIdx] = key;
      auto it = engines.find(resName);
      if (it == engines.end())
        return "stream references unknown ARef resource: " + resName;
      if (issIdx < 0 || issIdx >= it->second.r.getTotalIssuers())
        return "stream issuer index out of range for resource: " + resName;
      it->second.issuers[issIdx].stream = list;
      for (Id id : list) {
        if (id < 0 || id >= static_cast<Id>(graph.nodes.size()))
          return "stream contains out-of-bounds ARef node ID";
        if (inStream[id])
          return "duplicate ARef node ID across issuer streams";
        const Node &n = graph.nodes[id];
        if (!n.resource.empty() &&
            n.usesStorer() != (issIdx >= it->second.r.numIssuers))
          return "ARef store tasks require a dedicated storer issuer";
        inStream[id] = true;
      }
    }
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
      if (!graph.nodes[i].resource.empty() && !inStream[i])
        return "hardware ARef task missing from issuer streams";
    }

    for (;;) {
      if (std::string err = retireCompletions(); !err.empty())
        return err;
      if (sequence == static_cast<Id>(graph.nodes.size()) && events.empty())
        break;
      for (auto &[resName, eng] : engines) {
        if (std::string err = dispatchStream(resName, eng); !err.empty())
          return err;
        if (std::string err = issueHeads(eng); !err.empty())
          return err;
      }
      if (std::string err = retireCompletions(); !err.empty())
        return err;
      if (sequence == static_cast<Id>(graph.nodes.size()) && events.empty())
        break;
      Tick next = nextTimestamp();
      if (next == kNever)
        return "deadlock: no pending completions or legal in-order ARef issue";
      recordStalls(next - now);
      now = next;
    }

    out.makespan = now;
    for (const auto &[bufName, slot] : buffers) {
      if (slot.state != SlotBuffer::Empty)
        return "ARef buffer still live at exit: " + bufName;
    }

    for (size_t i = 0; i < graph.nodes.size(); ++i) {
      const Node &n = graph.nodes[i];
      if (n.resource.empty())
        continue;
      auto &eng = engines.at(n.resource);
      const Placement &p = out.placements[i];
      Cost c = dag.costs[i];
      eng.service += eng.r.rate ? static_cast<double>(n.work) / eng.r.rate
                                : std::min(out.makespan - p.start, c.interval);
    }
    for (const auto &[resName, eng] : engines) {
      double cap = static_cast<double>(eng.r.numUnits) * out.makespan;
      out.utilization[resName] = cap ? eng.busy / cap : 0.0;
      out.throughput[resName] = cap ? eng.service / cap : 0.0;
    }
    return {};
  }
};

// Event-driven static list scheduler for strict in-order issuers.
// Places ready tasks onto (resource, issuer) streams only when their cross-
// stream / buffer prerequisites are ready, preventing head-of-line stalls.
struct StaticListScheduler {
  const Graph &graph;
  const Machine &machine;
  const Dependencies &dag;

  std::map<std::pair<std::string, int64_t>, std::vector<int64_t>> streams;
  std::map<std::string, SlotBuffer> buffers;
  std::vector<Id> pendingDeps;
  std::vector<bool> completed;
  std::vector<bool> scheduled;

  struct SimIssuer {
    Id inflight = 0;
    Tick dispatchedAt = -1;
    Id dispatchedThisTick = 0;
    std::vector<Id> fifo;
  };
  struct SimEngine {
    const Resource &r;
    std::vector<SimIssuer> issuers;
    std::vector<Tick> unitAvailable;
    explicit SimEngine(const Resource &r)
        : r(r), issuers(r.getTotalIssuers()), unitAvailable(r.numUnits, 0) {}

    // Prefer the least used compatible FIFO this tick. Loader and storer
    // queues have independent dispatch limits but share unitAvailable.
    Id chooseIssuer(bool storer, Tick tick) const {
      Id best = -1, least = r.issueWidth;
      Id begin = r.issuerIndex(storer, 0);
      Id end = storer ? r.getTotalIssuers() : r.numIssuers;
      for (Id i = begin; i < end; ++i) {
        const SimIssuer &q = issuers[i];
        if (static_cast<Id>(q.fifo.size()) >= r.queueDepth ||
            q.inflight >= r.maxInflight)
          continue;
        Id count = q.dispatchedAt == tick ? q.dispatchedThisTick : 0;
        if (count < least) {
          best = i;
          least = count;
          if (!least)
            break;
        }
      }
      return best;
    }
  };
  std::map<std::string, SimEngine> engines;
  std::vector<std::pair<std::string, Id>> assignedIssuer;

  using Event = std::pair<Tick, Id>;
  std::priority_queue<Event, std::vector<Event>, std::greater<Event>> events;
  Tick now = 0;
  Id scheduledHwCount = 0, totalHwCount = 0;

  StaticListScheduler(const Graph &g, const Machine &m, const Dependencies &d)
      : graph(g), machine(m), dag(d), pendingDeps(d.indegree),
        completed(g.nodes.size(), false), scheduled(g.nodes.size(), false),
        assignedIssuer(g.nodes.size(), {"", -1}) {
    for (const auto &[name, r] : machine.resources)
      engines.try_emplace(name, r);
    for (const Node &n : graph.nodes)
      if (!n.resource.empty())
        ++totalHwCount;
  }

  void complete(Id id) {
    if (completed[id])
      return;
    completed[id] = true;
    for (Id u : dag.users[id])
      --pendingDeps[u];
  }

  // Advance any state node (reserve/modify_enter/publish/acquire/release/wait)
  // whose dependencies and slot preconditions are satisfied at `now`.
  std::string pumpStateNodes() {
    for (;;) {
      bool changed = false;
      for (size_t i = 0; i < graph.nodes.size(); ++i) {
        if (completed[i] || !graph.nodes[i].resource.empty() ||
            pendingDeps[i] != 0)
          continue;
        const Node &n = graph.nodes[i];
        if (!n.buffer.empty()) {
          std::string err;
          int status = buffers[n.buffer].canApply(n, err);
          if (status < 0)
            return err + ": " + n.buffer;
          if (status == 0)
            continue;
          // Only fire reserve/modify_enter/acquire once at least one dependent
          // hardware task has all of its OTHER (non-gate) deps ready, OR if no
          // hardware task depends on it, so we don't lock a shared slot early
          // for a blocked task when another task could run.
          // Note: slot generations are strictly ordered by explicit release->
          // reserve DAG edges in Graph, so eager transition is always
          // race-free!
          err = buffers[n.buffer].apply(n);
          if (!err.empty())
            return err + ": " + n.buffer;
        }
        complete(static_cast<Id>(i));
        changed = true;
      }
      if (!changed)
        break;
    }
    return {};
  }

  std::string build() {
    for (;;) {
      while (!events.empty() && events.top().first == now) {
        Id done = events.top().second;
        events.pop();
        const auto &[res, iss] = assignedIssuer[done];
        --engines.at(res).issuers[iss].inflight;
        complete(done);
      }
      if (std::string err = pumpStateNodes(); !err.empty())
        return err;

      if (scheduledHwCount == totalHwCount && events.empty())
        break;

      // For each resource, greedily select ready hardware tasks sorted by
      // critical-path rank (and node ID tie-break) and assign to available
      // issuers in round-robin / least-loaded order.
      for (auto &[resName, eng] : engines) {
        Id freeUnits = 0;
        for (Tick avail : eng.unitAvailable)
          if (avail <= now)
            ++freeUnits;
        if (freeUnits == 0)
          continue;

        std::vector<Id> readyTasks;
        for (size_t i = 0; i < graph.nodes.size(); ++i) {
          if (scheduled[i] || graph.nodes[i].resource != resName)
            continue;
          if (pendingDeps[i] == 0)
            readyTasks.push_back(static_cast<Id>(i));
        }
        if (readyTasks.empty())
          continue;
        std::sort(readyTasks.begin(), readyTasks.end(), [&](Id a, Id b) {
          if (dag.rank[a] != dag.rank[b])
            return dag.rank[a] > dag.rank[b];
          return a < b;
        });

        // Commit only as many ready tasks as there are free shared units.
        // A full input FIFO must not prevent dispatch to a free output FIFO.
        for (Id task : readyTasks) {
          Id issIdx = eng.chooseIssuer(graph.nodes[task].usesStorer(), now);
          if (issIdx < 0)
            continue;
          SimIssuer &q = eng.issuers[issIdx];
          if (q.dispatchedAt != now) {
            q.dispatchedAt = now;
            q.dispatchedThisTick = 0;
          }
          scheduled[task] = true;
          ++scheduledHwCount;
          assignedIssuer[task] = {resName, issIdx};
          streams[{resName, issIdx}].push_back(task);
          q.fifo.push_back(task);
          ++q.inflight;
          ++q.dispatchedThisTick;
          if (!--freeUnits)
            break;
        }

        // Issue FIFO heads to available execution units at `now`.
        std::vector<Id> issuedThisTick(eng.issuers.size(), 0);
        for (;;) {
          auto unitIt = std::min_element(eng.unitAvailable.begin(),
                                         eng.unitAvailable.end());
          if (unitIt == eng.unitAvailable.end() || *unitIt > now)
            break;
          Id chosen = -1;
          for (Id issIdx = 0; issIdx < static_cast<Id>(eng.issuers.size());
               ++issIdx) {
            if (issuedThisTick[issIdx] >= eng.r.issueWidth ||
                eng.issuers[issIdx].fifo.empty())
              continue;
            Id head = eng.issuers[issIdx].fifo.front();
            if (pendingDeps[head] == 0) {
              chosen = issIdx;
              break;
            }
          }
          if (chosen < 0)
            break;
          Id task = eng.issuers[chosen].fifo.front();
          eng.issuers[chosen].fifo.erase(eng.issuers[chosen].fifo.begin());
          ++issuedThisTick[chosen];
          Cost c = dag.costs[task];
          if (std::max(c.interval, c.latency) >= kNever - now)
            return "ARef schedule time overflow";
          *unitIt = now + c.interval;
          events.emplace(now + c.latency, task);
        }
      }

      if (scheduledHwCount == totalHwCount && events.empty()) {
        if (std::string err = pumpStateNodes(); !err.empty())
          return err;
        break;
      }

      // Compute next simulation timestamp for the list scheduler.
      Tick next = events.empty() ? kNever : events.top().first;
      for (const auto &[resName, eng] : engines) {
        Tick unitReady = *std::min_element(eng.unitAvailable.begin(),
                                           eng.unitAvailable.end());
        Tick candidate = std::max(unitReady, now + 1);
        bool inputReady = eng.chooseIssuer(false, candidate) >= 0;
        bool outputReady = eng.chooseIssuer(true, candidate) >= 0;
        for (size_t i = 0; i < graph.nodes.size(); ++i) {
          const Node &n = graph.nodes[i];
          if (!scheduled[i] && n.resource == resName && pendingDeps[i] == 0 &&
              (n.usesStorer() ? outputReady : inputReady)) {
            next = std::min(next, candidate);
            break;
          }
        }
        for (const SimIssuer &q : eng.issuers)
          if (!q.fifo.empty() && pendingDeps[q.fifo.front()] == 0)
            next = std::min(next, candidate);
      }
      if (next == kNever)
        return "deadlock: ARef static scheduler cannot make progress";
      now = next;
    }

    if (std::string err = pumpStateNodes(); !err.empty())
      return err;
    for (size_t i = 0; i < graph.nodes.size(); ++i)
      if (!completed[i])
        return "deadlock: unscheduled ARef state or task node";
    return {};
  }
};

} // namespace

std::string simulateOrderedStreams(
    const Graph &graph, const Machine &machine,
    const std::map<std::pair<std::string, int64_t>, std::vector<int64_t>>
        &streams,
    Schedule &schedule) {
  Dependencies dag;
  if (std::string err = dag.analyze(graph, machine); !err.empty())
    return err;
  return OrderedReplay(graph, machine, dag, schedule).run(streams);
}

std::string scheduleGraphStatic(const Graph &graph, const Machine &machine,
                                Schedule &schedule,
                                std::vector<TaskPriority> *priorities) {
  Dependencies dag;
  if (std::string err = dag.analyze(graph, machine); !err.empty())
    return err;
  StaticListScheduler listSched(graph, machine, dag);
  if (std::string err = listSched.build(); !err.empty())
    return err;
  if (priorities) {
    priorities->resize(graph.nodes.size());
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
      Cost c = dag.costs[i];
      (*priorities)[i] = {dag.rank[i], std::min(c.interval, c.latency)};
    }
  }
  return OrderedReplay(graph, machine, dag, schedule).run(listSched.streams);
}

} // namespace buddy::aref
