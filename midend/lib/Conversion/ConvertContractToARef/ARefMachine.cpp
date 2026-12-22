//===- ARefMachine.cpp - Task queues and logical buffer replay ------------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "Analysis/ARefMachine.h"
#include <algorithm>
#include <functional>
#include <limits>
#include <queue>
#include <set>
#include <utility>

namespace buddy::aref {
namespace {
using Tick = int64_t;
using Id = int64_t;
constexpr Tick never = std::numeric_limits<Tick>::max();

Tick ceilDiv(Tick n, Tick d) { return n / d + (n % d != 0); }

// No dispatch or execution delay is charged for a completion callback.
// Task latency and the interval between two starts are independent. A
// bandwidth-limited transfer occupies the port for at least work/rate.
struct Cost {
  Tick latency = 0, interval = 0;
};

struct Dependencies {
  std::vector<std::vector<Id>> users;
  std::vector<Id> pending, order;
  std::vector<Cost> costs;
  std::vector<Tick> rank;
  Tick criticalPath = 0, throughputBound = 0;

  std::string analyze(const Graph &graph, const Machine &machine) {
    for (const auto &[name, r] : machine.resources)
      if (name.empty() || r.numUnits < 1 || r.numIssuers < 1 ||
          r.issueWidth < 1 || r.queueDepth < 1 || r.maxInflight < 1 ||
          r.windowSize < 1 || r.latency < 1 || r.initiationInterval < 1 ||
          r.rate < 0)
        return "invalid ARef resource configuration: " + name;

    Id count = graph.nodes.size();
    users.resize(count);
    costs.resize(count);
    rank.resize(count);
    std::map<std::string, Tick> service;
    std::vector<Id> roots;
    for (Id i = 0; i < count; ++i) {
      const Node &node = graph.nodes[i];
      for (Id dep : node.deps) {
        if (dep < 0 || dep >= count)
          return "invalid ARef task dependency";
        users[dep].push_back(i);
      }
      pending.push_back(node.deps.size());
      if (node.deps.empty())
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
      if (duration >= never - r.latency)
        return "ARef task latency overflow";
      Cost c{r.latency + duration, std::max(duration, r.initiationInterval)};
      costs[i] = c;
      // min(II, latency) cycles cannot overlap on the same unit, even
      // when its final task has an interval extending beyond the run.
      Tick &sum = service[node.resource];
      if (sum > never - std::min(c.interval, c.latency))
        return "ARef resource demand overflow";
      sum += std::min(c.interval, c.latency);
    }
    for (auto &[name, sum] : service) {
      const Resource &r = machine.resources.at(name);
      throughputBound = std::max(throughputBound, ceilDiv(sum, r.numUnits));
    }

    // The graph need not be numbered in topological order. Compute the
    // longest remaining path, then project a priority topological traversal
    // onto each resource. Every predecessor appears before its dependents,
    // even with one entry per FIFO and strictly ordered issue.
    auto remaining = pending;
    std::vector<Id> topo = roots;
    for (size_t j = 0; j < topo.size(); ++j)
      for (Id next : users[topo[j]])
        if (!--remaining[next])
          topo.push_back(next);
    if (topo.size() != graph.nodes.size())
      return "deadlock: cycle in ARef task or buffer dependencies";
    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
      Id i = *it;
      for (Id next : users[i])
        rank[i] = std::max(rank[i], rank[next]);
      if (rank[i] >= never - costs[i].latency)
        return "ARef critical path overflow";
      rank[i] += costs[i].latency;
      criticalPath = std::max(criticalPath, rank[i]);
    }
    auto lowerPriority = [&](Id a, Id b) {
      return rank[a] != rank[b] ? rank[a] < rank[b] : a > b;
    };
    std::priority_queue<Id, std::vector<Id>, decltype(lowerPriority)> ready(
        lowerPriority, std::move(roots));
    remaining = pending;
    while (!ready.empty()) {
      Id i = ready.top();
      ready.pop();
      order.push_back(i);
      for (Id next : users[i])
        if (!--remaining[next])
          ready.push(next);
    }
    return {};
  }
};

// 'Consuming' persists even when the current readers have finished but
// another expected reader has not acquired its lease yet.
struct Buffer {
  enum { Empty, Producing, Full, Consuming } state = Empty;
  Id generation = -1, remaining = 0;
  std::set<Id> acquired, readers;

  std::string apply(const Node &n) {
    if (n.kind == "reserve") {
      if (state != Empty || n.generation <= generation || n.readers < 1)
        return "overwrite of a live or stale ARef generation";
      generation = n.generation;
      remaining = n.readers;
      acquired.clear();
      state = Producing;
    } else if (n.generation != generation) {
      return "wrong ARef buffer generation";
    } else if (n.kind == "publish") {
      if (state != Producing)
        return "publication without an ARef writer";
      state = Full;
    } else if (n.kind == "acquire") {
      if ((state != Full && state != Consuming) || !remaining ||
          !acquired.insert(n.source).second)
        return "invalid ARef reader acquisition";
      --remaining;
      readers.insert(n.source);
      state = Consuming;
    } else if (n.kind == "release") {
      if (state != Consuming || !readers.erase(n.source))
        return "invalid ARef reader return";
      if (!remaining && readers.empty())
        state = Empty;
    } else {
      return "unknown ARef buffer transition";
    }
    return {};
  }
};

struct Issuer {
  std::vector<Id> queue;
  Id inflight = 0;

  Id capacity(const Resource &r) const {
    return std::min(r.queueDepth - Id(queue.size()), r.maxInflight - inflight);
  }

  Id window(const Resource &r) const {
    return std::min<Id>(queue.size(), r.outOfOrder ? r.windowSize : 1);
  }

  // The oldest ready task in the issue window wins ties.
  Id select(const Resource &r, const std::vector<Id> &pending) const {
    for (Id j = 0; j < window(r); ++j)
      if (!pending[queue[j]])
        return j;
    return -1;
  }
};

struct Engine {
  const Resource &r;
  std::vector<Id> stream;
  size_t cursor = 0;
  std::vector<Issuer> issuers;
  std::vector<Tick> available;

  explicit Engine(const Resource &r) : r(r) {}
  void initialize() {
    issuers.resize(std::min<Id>(stream.size(), r.numIssuers));
    available.resize(std::min<Id>(stream.size(), r.numUnits));
  }
  bool hasMore() const { return cursor < stream.size(); }
};

// Dispatch is a FIFO admission. It may precede data readiness. Issue can
// only occur after all prerequisite completions and reserves the chosen
// unit for one initiation interval. Completion both releases inflight
// credit and drives publication/return callbacks at that same timestamp.
struct Simulation {
  const Graph &graph;
  Dependencies &dag;
  Schedule &out;
  std::map<std::string, Engine> engines;
  std::map<std::string, Buffer> buffers;
  using Event = std::pair<Tick, Id>;
  std::priority_queue<Event, std::vector<Event>, std::greater<Event>> events;
  std::queue<Id> callbacks;
  Id sequence = 0;
  Tick now = 0;

  Simulation(const Graph &g, Dependencies &d, Schedule &s)
      : graph(g), dag(d), out(s) {}

  void complete(Id id) {
    for (Id next : dag.users[id])
      if (!--dag.pending[next] && graph.nodes[next].resource.empty())
        callbacks.push(next);
  }

  std::string retire() {
    while (!events.empty() && events.top().first == now) {
      Id i = events.top().second;
      events.pop();
      Engine &engine = engines.at(graph.nodes[i].resource);
      --engine.issuers[out.placements[i].issuer].inflight;
      complete(i);
    }
    while (!callbacks.empty()) {
      Id i = callbacks.front();
      callbacks.pop();
      const Node &n = graph.nodes[i];
      if (!n.buffer.empty()) {
        auto error = buffers[n.buffer].apply(n);
        if (!error.empty())
          return error + ": " + n.buffer;
      }
      out.placements[i] = {-1, -1, now, now, now, now, sequence++};
      complete(i);
    }
    return {};
  }

  void dispatch(Engine &engine) {
    // Distribute an issue group across available issuers, one lane at
    // a time. Never make an issuer wait on a different issuer's FIFO.
    for (Id lane = 0; lane < engine.r.issueWidth && engine.hasMore(); ++lane) {
      bool admitted = false;
      for (Id j = 0; j < Id(engine.issuers.size()) && engine.hasMore(); ++j) {
        Issuer &q = engine.issuers[j];
        if (!q.capacity(engine.r))
          continue;
        Id i = engine.stream[engine.cursor++];
        q.queue.push_back(i);
        ++q.inflight;
        out.placements[i].issuer = j;
        out.placements[i].dispatch = now;
        admitted = true;
      }
      if (!admitted)
        break;
    }
  }

  std::string issue(Engine &engine) {
    for (Issuer &q : engine.issuers) {
      for (Id lane = 0; lane < engine.r.issueWidth; ++lane) {
        Id pos = q.select(engine.r, dag.pending);
        if (pos < 0)
          break;
        auto unit =
            std::min_element(engine.available.begin(), engine.available.end());
        if (*unit > now)
          return {};
        Id i = q.queue[pos];
        q.queue.erase(q.queue.begin() + pos);
        Cost c = dag.costs[i];
        if (std::max(c.interval, c.latency) >= never - now)
          return "ARef simulation time overflow";
        *unit = now + c.interval;
        Placement &p = out.placements[i];
        p.unit = unit - engine.available.begin();
        p.issue = p.start = now;
        p.end = now + c.latency;
        p.sequence = sequence++;
        events.emplace(p.end, i);
      }
    }
    return {};
  }

  Tick nextEvent() const {
    Tick next = events.empty() ? never : events.top().first;
    for (const auto &[name, engine] : engines) {
      for (const Issuer &q : engine.issuers) {
        if (engine.hasMore() && q.capacity(engine.r))
          return now + 1;
        if (q.select(engine.r, dag.pending) < 0)
          continue;
        Tick unit =
            *std::min_element(engine.available.begin(), engine.available.end());
        next = std::min(next, std::max(unit, now + 1));
      }
    }
    return next;
  }

  // Stall counters are in issuer-ticks. Dispatch pressure and issue
  // stalls may coincide, so the different counters must not be added.
  void stalls(Tick elapsed) {
    for (auto &entry : engines) {
      const std::string &name = entry.first;
      Engine &e = entry.second;
      for (Issuer &q : e.issuers) {
        auto add = [&](const char *reason) {
          Tick &counter = out.stalls[name + reason];
          counter += std::min(elapsed, never - counter);
        };
        if (e.hasMore() && !q.capacity(e.r))
          add(q.inflight == e.r.maxInflight ? ".inflight" : ".fifo");
        if (q.queue.empty())
          continue;
        if (q.select(e.r, dag.pending) >= 0) {
          if (*std::min_element(e.available.begin(), e.available.end()) > now)
            add(".unit");
          continue;
        }
        bool buffer = false;
        for (Id dep : graph.nodes[q.queue.front()].deps)
          buffer |= !graph.nodes[dep].buffer.empty() &&
                    (dag.pending[dep] || out.placements[dep].end > now);
        add(buffer ? ".buffer" : ".dependency");
      }
    }
  }

  std::string run(const Machine &machine) {
    out = Schedule{};
    out.criticalPath = dag.criticalPath;
    out.throughputBound = dag.throughputBound;
    out.placements.resize(graph.nodes.size());
    for (Id i : dag.order) {
      const Node &n = graph.nodes[i];
      if (!n.resource.empty())
        engines.try_emplace(n.resource, machine.resources.at(n.resource))
            .first->second.stream.push_back(i);
      else if (!dag.pending[i])
        callbacks.push(i);
    }
    for (auto &[name, engine] : engines)
      engine.initialize();

    for (;;) {
      if (auto error = retire(); !error.empty())
        return error;
      if (sequence == Id(graph.nodes.size()) && events.empty())
        break;
      for (auto &[name, engine] : engines) {
        dispatch(engine);
        if (auto error = issue(engine); !error.empty())
          return error;
      }
      Tick next = nextEvent();
      if (next == never)
        return "ARef queue deadlock: no pending completions or legal issue";
      stalls(next - now);
      now = next;
    }
    out.makespan = now;
    for (auto &[name, buffer] : buffers)
      if (buffer.state != Buffer::Empty)
        return "ARef buffer still live at exit: " + name;
    return {};
  }
};

// Replay a candidate in issue order, admitting tasks from its dispatch
// trace. Do not require greedy scheduling. In particular, a different
// legal choice among ready instructions in the window is acceptable.
struct QueueCheck {
  Tick lastDispatch = -1, lastIssue = -1;
  Id dispatched = 0, issued = 0;
  std::vector<Id> queue;
  std::priority_queue<Tick, std::vector<Tick>, std::greater<Tick>> executing;

  std::string admit(Id i, Tick t, const Resource &r) {
    if (lastDispatch != t) {
      lastDispatch = t;
      dispatched = 0;
    }
    if (++dispatched > r.issueWidth)
      return "ARef dispatch width exceeded";
    while (!executing.empty() && executing.top() <= t)
      executing.pop();
    if (Id(queue.size()) >= r.queueDepth ||
        Id(executing.size() + queue.size()) >= r.maxInflight)
      return "ARef queue or inflight capacity exceeded";
    queue.push_back(i);
    return {};
  }

  std::string execute(Id i, const Placement &p, const Resource &r) {
    if (lastIssue != p.issue) {
      lastIssue = p.issue;
      issued = 0;
    }
    if (++issued > r.issueWidth)
      return "ARef issue width exceeded";
    auto limit = queue.begin() +
                 std::min<Id>(queue.size(), r.outOfOrder ? r.windowSize : 1);
    auto pos = std::find(queue.begin(), limit, i);
    if (pos == limit)
      return "ARef issue outside the legal queue window";
    queue.erase(pos);
    executing.push(p.end);
    return {};
  }
};

struct UnitCheck {
  Tick next = 0, end = 0;
};

struct Replay {
  const Resource &r;
  std::vector<Id> stream;
  size_t admitted = 0;
  std::map<Id, QueueCheck> queues;
  std::map<Id, UnitCheck> units;
  double busy = 0, service = 0;

  explicit Replay(const Resource &r) : r(r) {}
  std::string check(Id i, const Schedule &s, const Cost &c, Id work) {
    const Placement &p = s.placements[i];
    while (admitted < stream.size()) {
      Id next = stream[admitted];
      const Placement &a = s.placements[next];
      if (a.dispatch > p.issue)
        break;
      if (a.issuer < 0 || a.issuer >= r.numIssuers ||
          (admitted &&
           a.dispatch < s.placements[stream[admitted - 1]].dispatch))
        return "invalid ARef dispatcher assignment or admission order";
      if (auto error = queues[a.issuer].admit(next, a.dispatch, r);
          !error.empty())
        return error;
      ++admitted;
    }
    if (auto error = queues[p.issuer].execute(i, p, r); !error.empty())
      return error;
    if (p.unit < 0 || p.unit >= r.numUnits)
      return "invalid ARef execution unit";
    auto &unit = units[p.unit];
    if (p.start < unit.next || c.interval >= never - p.start)
      return "ARef unit initiation interval violated";
    unit.next = p.start + c.interval;
    // Two tasks can execute concurrently in a pipelined unit. Only count
    // uncovered portions of each interval. Throughput tracks the fraction
    // of peak work completed. Without a rate, use occupied initiation slots
    // clipped to the measurement horizon.
    busy += std::max<Tick>(0, p.end - std::max(unit.end, p.start));
    unit.end = std::max(unit.end, p.end);
    service += r.rate ? double(work) / r.rate
                      : std::min(s.makespan - p.start, c.interval);
    return {};
  }
};

// A replay also computes the two forms of utilization. It checks lease
// transitions independently of the scheduling policy, in global sequence
// order to account for zero-latency transitions at a shared timestamp.
std::string replay(const Graph &graph, const Machine &machine,
                   const Dependencies &dag, const Schedule &s,
                   Schedule *metrics) {
  Id count = graph.nodes.size();
  if (Id(s.placements.size()) != count || s.criticalPath != dag.criticalPath ||
      s.throughputBound != dag.throughputBound ||
      s.makespan < std::max(dag.criticalPath, dag.throughputBound))
    return "ARef schedule size or bounds mismatch";
  std::vector<Id> sequence(count, -1);
  std::map<std::string, Replay> engines;
  for (const auto &[name, resource] : machine.resources)
    engines.try_emplace(name, resource);
  for (Id i : dag.order) {
    const auto &p = s.placements[i];
    if (p.sequence < 0 || p.sequence >= count || sequence[p.sequence] != -1)
      return "invalid or duplicate ARef issue sequence";
    sequence[p.sequence] = i;
    const auto &n = graph.nodes[i];
    if (!n.resource.empty())
      engines.at(n.resource).stream.push_back(i);
  }
  Tick previous = 0, finish = 0;
  std::map<std::string, Buffer> buffers;
  for (Id i : sequence) {
    const Node &n = graph.nodes[i];
    const Placement &p = s.placements[i];
    if (p.dispatch < 0 || p.dispatch > p.issue || p.issue < previous ||
        p.issue != p.start || p.end < p.start || p.end > s.makespan ||
        p.end - p.start != dag.costs[i].latency)
      return "invalid ARef placement time";
    previous = p.issue;
    finish = std::max(finish, p.end);
    for (Id dep : n.deps) {
      const auto &d = s.placements[dep];
      if (d.end > p.issue || d.sequence >= p.sequence)
        return "ARef issue precedes its dependency completion";
    }
    if (n.resource.empty()) {
      if (p.issuer != -1 || p.unit != -1 || p.dispatch != p.issue)
        return "ARef completion callback assigned to a hardware queue";
      if (!n.buffer.empty()) {
        auto error = buffers[n.buffer].apply(n);
        if (!error.empty())
          return error + ": " + n.buffer;
      }
    } else if (auto error =
                   engines.at(n.resource).check(i, s, dag.costs[i], n.work);
               !error.empty())
      return error;
  }
  if (finish != s.makespan)
    return "ARef final completion disagrees with makespan";
  for (auto &[name, buffer] : buffers)
    if (buffer.state != Buffer::Empty)
      return "ARef buffer still live at exit: " + name;
  if (metrics) {
    for (const auto &[name, e] : engines) {
      double capacity = double(e.r.numUnits) * s.makespan;
      metrics->utilization[name] = capacity ? e.busy / capacity : 0;
      metrics->throughput[name] = capacity ? e.service / capacity : 0;
    }
  }
  return {};
}

} // namespace

std::string scheduleGraph(const Graph &graph, const Machine &machine,
                          Schedule &schedule) {
  Dependencies dag;
  if (auto error = dag.analyze(graph, machine); !error.empty())
    return error;
  if (auto error = Simulation(graph, dag, schedule).run(machine);
      !error.empty())
    return error;
  return replay(graph, machine, dag, schedule, &schedule);
}

std::string verifySchedule(const Graph &graph, const Machine &machine,
                           const Schedule &schedule) {
  Dependencies dag;
  if (auto error = dag.analyze(graph, machine); !error.empty())
    return error;
  return replay(graph, machine, dag, schedule, nullptr);
}
} // namespace buddy::aref
