//===- ARefMachine.h - Abstract task graph and queues -----------*- C++ -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_ANALYSIS_AREFMACHINE_H
#define BUDDY_ANALYSIS_AREFMACHINE_H

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace buddy::aref {
struct Resource {
  int64_t numUnits = 1, numIssuers = 1, issueWidth = 1;
  int64_t queueDepth = 8, maxInflight = 12, windowSize = 1;
  bool outOfOrder = false;
  int64_t latency = 1, initiationInterval = 1, rate = 0;
};
struct Machine {
  std::map<std::string, Resource> resources;
};
// ID is the index in Graph::nodes. m,n are tile indices. panel is an
// ordinal, k is its element offset, rows/cols/width are valid extents.
// State operations have resource="" and kind reserve/publish/acquire/release.
// buffer names identify logical slots. Generation tags are per slot.
struct Node {
  std::string kind, resource, buffer;
  int64_t source = -1, m = -1, n = -1, panel = -1;
  int64_t k = 0, rows = 0, cols = 0, width = 0;
  int64_t work = 0, generation = 0, readers = 1;
  std::vector<int64_t> deps;
  // For a refined GEMM dot, the two incoming loads (including shared loads).
  int64_t inputA = -1, inputB = -1;
};
struct Graph {
  std::vector<Node> nodes;
  int64_t tileCount = 0, panelCount = 0;
};
struct Placement {
  int64_t issuer = 0, unit = 0, dispatch = 0, issue = 0, start = 0, end = 0;
  int64_t sequence = 0;
};
struct Schedule {
  std::vector<Placement> placements;
  int64_t makespan = 0, criticalPath = 0, throughputBound = 0;
  std::map<std::string, double> utilization, throughput;
  std::map<std::string, int64_t> stalls;
};

std::string scheduleGraph(const Graph &graph, const Machine &machine,
                          Schedule &schedule);
std::string verifySchedule(const Graph &graph, const Machine &machine,
                           const Schedule &schedule);
} // namespace buddy::aref
#endif
