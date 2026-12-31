//===- ARefMachine.h - Strict in-order abstract machine ---------*- C++ -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_ANALYSIS_AREFMACHINE_H
#define BUDDY_ANALYSIS_AREFMACHINE_H

#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace buddy::aref {

// Strict in-order resource model. Dynamic out-of-order issue windows do not
// exist: each issuer owns an ordered instruction stream and an in-order FIFO.
struct Resource {
  int64_t numIssuers = 1;
  int64_t numUnits = 1;
  int64_t issueWidth = 1;
  int64_t queueDepth = 8;
  int64_t maxInflight = 12;
  int64_t latency = 1;
  int64_t initiationInterval = 1;
  int64_t rate = 0;
  // Only the copy resource has dedicated writeback queues. The machine
  // defaults and config readers provide one unless explicitly configured.
  int64_t numStorers = 0;

  int64_t getTotalIssuers() const { return numIssuers + numStorers; }
  // IR indices are local to @loader or @storer. A shared resource indexes
  // independent FIFOs by placing the storer queues after the other issuers.
  int64_t issuerIndex(bool storer, int64_t local) const {
    return (storer ? numIssuers : 0) + local;
  }

  bool operator==(const Resource &other) const {
    return numIssuers == other.numIssuers && numStorers == other.numStorers &&
           numUnits == other.numUnits && issueWidth == other.issueWidth &&
           queueDepth == other.queueDepth && maxInflight == other.maxInflight &&
           latency == other.latency &&
           initiationInterval == other.initiationInterval && rate == other.rate;
  }
  bool operator!=(const Resource &other) const { return !(*this == other); }
};

struct Machine {
  std::string name;
  std::map<std::string, Resource> resources;
  std::map<std::string, std::string> engines;

  std::string resolveEngine(const std::string &symbol) const {
    auto it = engines.find(symbol);
    if (it != engines.end())
      return resources.count(it->second) ? it->second : std::string();
    return resources.count(symbol) ? symbol : std::string();
  }

  std::string defaultEngineFor(const std::string &resource) const {
    for (const auto &[eng, res] : engines)
      if (res == resource && eng != "storer")
        return eng;
    return resource;
  }

  std::string validate() const {
    if (resources.empty())
      return "expected at least one ARef resource";
    for (const auto &[resName, r] : resources) {
      if (resName.empty() || r.numIssuers < 1 || r.numUnits < 1 ||
          (resName == "copy" ? r.numStorers < 1 : r.numStorers != 0) ||
          r.numStorers > std::numeric_limits<int64_t>::max() - r.numIssuers ||
          r.issueWidth < 1 || r.queueDepth < 1 || r.maxInflight < 1 ||
          r.latency < 1 || r.initiationInterval < 1 || r.rate < 0)
        return "invalid ARef resource configuration: " + resName;
    }
    for (const auto &[eng, res] : engines) {
      if (eng == "storer" && res != "copy")
        return "ARef engine 'storer' must bind to resource 'copy'";
      if (eng.empty() || !resources.count(res))
        return "ARef engine '" + eng + "' binds to unknown resource '" + res +
               "'";
    }
    return {};
  }
};

// Internal task/state node used by static scheduling and simulation trace I/O.
struct Node {
  std::string kind, resource, engine, buffer, waitReason;
  int64_t source = -1, slot = 0, pc = -1;
  int64_t m = -1, n = -1, panel = -1;
  int64_t k = 0, rows = 0, cols = 0, width = 0;
  int64_t work = 0, generation = 0, fromGeneration = -1, readers = 1;
  std::vector<int64_t> deps;
  int64_t inputA = -1, inputB = -1;

  bool usesStorer() const { return resource == "copy" && kind == "store"; }
};

struct Graph {
  std::vector<Node> nodes;
  int64_t tileCount = 0, panelCount = 0;
};

struct Placement {
  int64_t issuer = -1, unit = -1;
  int64_t dispatch = 0, issue = 0, start = 0, end = 0;
  int64_t sequence = 0;
  int64_t fifoDepth = 0, inflight = 0;
};

struct Schedule {
  std::vector<Placement> placements;
  // Ordered task node IDs assigned to each (resource, issuer) stream.
  std::map<std::pair<std::string, int64_t>, std::vector<int64_t>> streams;
  int64_t makespan = 0, criticalPath = 0, throughputBound = 0;
  std::map<std::string, double> utilization, throughput;
  std::map<std::string, int64_t> stalls;
};

// Optional per-node input to channel-aware partitioning. Rank is the longest
// remaining dependency path. Service is the demand used by throughputBound.
struct TaskPriority {
  int64_t rank = 0, service = 0;
};

// Deterministic resource-constrained static list scheduler for strict in-order
// issuers. Assigns hardware tasks to (resource, issuer) streams to minimize
// head-of-line blocking before materializing ARef IR.
std::string
scheduleGraphStatic(const Graph &graph, const Machine &machine,
                    Schedule &schedule,
                    std::vector<TaskPriority> *priorities = nullptr);

// Replay an already-ordered multi-issuer stream assignment on the strict
// in-order machine without reordering any issuer's task list.
std::string simulateOrderedStreams(
    const Graph &graph, const Machine &machine,
    const std::map<std::pair<std::string, int64_t>, std::vector<int64_t>>
        &streams,
    Schedule &schedule);

} // namespace buddy::aref

#endif // BUDDY_ANALYSIS_AREFMACHINE_H
