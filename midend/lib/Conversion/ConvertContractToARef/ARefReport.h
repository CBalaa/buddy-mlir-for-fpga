//===- ARefReport.h - Offline ARef timing diagnostics -----------*- C++ -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_CONVERSION_AREFREPORT_H
#define BUDDY_CONVERSION_AREFREPORT_H

#include "Analysis/ARefMachine.h"
#include "llvm/Support/JSON.h"
#include <algorithm>
#include <limits>
#include <utility>

namespace buddy::aref {

// Materialize the trace only for an explicitly requested diagnostic. Chunks
// execute in series and each has an independent logical slot namespace.
class ScheduleReport {
  using Object = llvm::json::Object;
  using Array = llvm::json::Array;
  using Times = std::map<std::string, double>;
  Array tasks, states;
  int64_t chunk = 0, makespan = 0, criticalPath = 0, throughputBound = 0;
  Times busy, service;
  std::map<std::string, int64_t> stalls;

  Object utilization(const Times &times) const {
    Object result;
    for (const auto &[name, ticks] : times)
      result[name] = makespan ? ticks / makespan : 0.;
    return result;
  }

public:
  // Accept schedules after replay verification. All local IDs (other than
  // source, which identifies an IR operation or lease) become global IDs.
  bool add(const Graph &graph, const Schedule &schedule) {
    constexpr int64_t limit = std::numeric_limits<int64_t>::max();
    if (schedule.makespan > limit - makespan)
      return false;
    const int64_t base = tasks.size();
    auto global = [base](int64_t id) { return id < 0 ? id : base + id; };
    std::vector<int64_t> order(graph.nodes.size());
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
      const auto &n = graph.nodes[i];
      const auto &p = schedule.placements[i];
      order[p.sequence] = i;
      Array deps;
      for (int64_t dep : n.deps)
        deps.push_back(global(dep));
      tasks.push_back(Object{{"id", global(i)},
                             {"chunk", chunk},
                             {"kind", n.kind},
                             {"resource", n.resource},
                             {"buffer", n.buffer},
                             {"source", n.source},
                             {"m", n.m},
                             {"n", n.n},
                             {"panel", n.panel},
                             {"k", n.k},
                             {"rows", n.rows},
                             {"cols", n.cols},
                             {"width", n.width},
                             {"work", n.work},
                             {"generation", n.generation},
                             {"readers", n.readers},
                             {"deps", std::move(deps)},
                             {"input_a", global(n.inputA)},
                             {"input_b", global(n.inputB)},
                             {"issuer", p.issuer},
                             {"unit", p.unit},
                             {"dispatch", makespan + p.dispatch},
                             {"issue", makespan + p.issue},
                             {"start", makespan + p.start},
                             {"end", makespan + p.end},
                             {"sequence", global(p.sequence)}});
    }

    // Several changes at the same timestamp must be observed in replay
    // order. A slot remains Consuming until every expected reader returns,
    // including readers who have yet to acquire a lease.
    std::map<std::string, int64_t> outstanding;
    for (int64_t i : order) {
      const auto &n = graph.nodes[i];
      if (!n.resource.empty() || n.buffer.empty())
        continue;
      auto &remaining = outstanding[n.buffer];
      const char *state = "Consuming";
      if (n.kind == "reserve") {
        remaining = n.readers;
        state = "Producing";
      } else if (n.kind == "publish") {
        state = "Full";
      } else if (n.kind == "release" && !--remaining) {
        state = "Empty";
      }
      const auto &task = *tasks[global(i)].getAsObject();
      Object event;
      for (const char *key :
           {"id", "chunk", "sequence", "kind", "buffer", "generation",
            "readers", "m", "n", "panel", "deps"})
        event[key] = *task.get(key);
      event["state"] = state;
      event["remaining"] = remaining;
      event["time"] = *task.get("end");
      states.push_back(std::move(event));
    }

    for (const auto &[name, fraction] : schedule.utilization)
      busy[name] += fraction * schedule.makespan;
    for (const auto &[name, fraction] : schedule.throughput)
      service[name] += fraction * schedule.makespan;
    for (const auto &[name, ticks] : schedule.stalls) {
      auto &count = stalls[name];
      count += std::min(ticks, limit - count);
    }
    makespan += schedule.makespan;
    criticalPath += schedule.criticalPath;
    throughputBound += schedule.throughputBound;
    ++chunk;
    return true;
  }

  Object take() {
    Object counters;
    for (const auto &[name, ticks] : stalls)
      counters[name] = ticks;
    Object metrics{{"offline_estimate", true},
                   {"board_run", false},
                   {"makespan", makespan},
                   {"critical_path", criticalPath},
                   {"throughput_bound", throughputBound},
                   {"task_count", tasks.size()},
                   {"utilization", utilization(busy)},
                   {"throughput_utilization", utilization(service)},
                   {"stalls", std::move(counters)}};
    Object result;
    result["metrics"] = std::move(metrics);
    result["tasks"] = std::move(tasks);
    result["states"] = std::move(states);
    return result;
  }
};

} // namespace buddy::aref
#endif
