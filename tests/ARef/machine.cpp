// RUN: c++ -std=c++17 -I%S/../../midend/include %s -o %t \
// RUN: %S/../../midend/lib/Conversion/ConvertContractToARef/ARefMachine.cpp
// RUN: %t
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
// Hand-computed issue times and invalid traces, independent of GEMM and BDL.

#include "Analysis/ARefMachine.h"
#include <cassert>
#include <limits>

using namespace buddy::aref;
namespace {
Node task(std::string resource, std::vector<int64_t> deps = {}) {
  Node n;
  n.resource = resource;
  n.kind = "work";
  n.deps = deps;
  return n;
}

Node state(std::string kind, int64_t source, std::vector<int64_t> deps = {}) {
  Node n = task("", deps);
  n.buffer = "slot";
  n.kind = kind;
  n.source = source;
  n.readers = 2;
  return n;
}

Schedule run(const Graph &g, const Machine &m) {
  Schedule s;
  assert(scheduleGraph(g, m, s).empty());
  assert(verifySchedule(g, m, s).empty());
  return s;
}

void issueWindow() {
  Graph g{{task("a"), task("b", {0}), task("b")}};
  Machine m;
  m.resources["a"].latency = 9;
  Resource &b = m.resources["b"];
  b.latency = 3;
  Schedule ordered = run(g, m);
  assert(ordered.criticalPath == 12 && ordered.makespan == 13);
  assert(ordered.placements[1].dispatch == 0);
  assert(ordered.placements[1].issue == 9);
  assert(ordered.placements[2].issue == 10);
  assert(ordered.stalls.at("b.dependency") == 9);

  b.outOfOrder = true;
  b.windowSize = 2;
  Schedule reordered = run(g, m);
  assert(reordered.placements[2].issue == 1 && reordered.makespan == 12);
  b.windowSize = 1;
  assert(!verifySchedule(g, m, reordered).empty());
  assert(run(g, m).makespan == ordered.makespan);
  b.windowSize = 2;
  b.queueDepth = 1;
  Schedule fifo = run(g, m);
  assert(fifo.stalls.at("b.fifo") == 9 && fifo.placements[2].dispatch == 10);
  b.queueDepth = 8;
  b.maxInflight = 1;
  Schedule serial = run(g, m);
  assert(serial.stalls.at("b.inflight") == 12);
  assert(serial.placements[2].dispatch == 12 && serial.makespan == 15);
  assert(!verifySchedule(g, m, ordered).empty());
}

void pipeline() {
  Graph g{{task("a"), task("a"), task("a"), task("a")}};
  Machine m;
  Resource &a = m.resources["a"];
  a.latency = 8;
  a.initiationInterval = 2;
  Schedule s = run(g, m);
  assert(s.makespan == 14 && s.criticalPath == 8 && s.throughputBound == 8);
  assert(s.utilization.at("a") == 1 && s.throughput.at("a") == 8.0 / 14);
  for (int j = 0; j < 4; ++j) {
    assert(s.placements[j].dispatch == j);
    assert(s.placements[j].start == 2 * j);
  }

  a.numUnits = 2;
  a.numIssuers = 2;
  Schedule two = run(g, m);
  assert(two.makespan == 10 && two.placements[1].issuer == 1);
  assert(two.placements[0].unit != two.placements[1].unit);
  two.placements[1].unit = two.placements[0].unit;
  assert(!verifySchedule(g, m, two).empty());
  a.numIssuers = 1;
  a.issueWidth = 2;
  Schedule wide = run(g, m);
  assert(wide.makespan == 10 && wide.placements[1].issuer == 0);
  a.issueWidth = 1;
  assert(!verifySchedule(g, m, wide).empty());

  a.numUnits = 1;
  a.rate = 32;
  for (auto &t : g.nodes)
    t.work = 129;
  // 5 transfer cycles, plus 8 cycles of pipeline latency.
  Schedule paced = run(g, m);
  assert(paced.placements[1].start == 5 && paced.placements[0].end == 13);
  assert(paced.makespan == 28 && paced.throughputBound == 20);
  assert(paced.throughput.at("a") == 4.0 * 129 / (32 * 28));
  a.latency = std::numeric_limits<int64_t>::max();
  assert(!scheduleGraph(g, m, s).empty());
}

void buffers() {
  Machine m;
  m.resources["a"].latency = 8;
  m.resources["b"].latency = 3;
  // The second write issues while the first is still in flight.
  // The second reader borrows *after* the first has already returned.
  Graph g{{state("reserve", 0), task("a", {0}), task("b", {0}),
           state("publish", 0, {1, 2}), state("acquire", 1, {3}),
           task("b", {4}), state("release", 1, {5}), task("a", {6}),
           state("acquire", 2, {3, 7}), task("a", {8}),
           state("release", 2, {9})}};
  Schedule s = run(g, m);
  assert(s.placements[2].issue < s.placements[1].end);
  assert(s.placements[3].issue == 8 && s.placements[4].issue == 8);
  assert(s.placements[6].issue == 11 && s.placements[8].issue == 19);
  assert(s.stalls.at("b.buffer") > 0);

  Graph invalid = g;
  invalid.nodes[8].source = 1;
  assert(!verifySchedule(invalid, m, s).empty());
  invalid = g;
  invalid.nodes[10].generation = 1;
  assert(!verifySchedule(invalid, m, s).empty());
  // A transient lack of active readers must not make the slot Empty.
  invalid = g;
  invalid.nodes.push_back(state("reserve", 0, {6}));
  invalid.nodes.back().generation = 1;
  auto error = scheduleGraph(invalid, m, s);
  assert(error.find("overwrite") != std::string::npos);
  invalid = g;
  invalid.nodes[0].deps = {10};
  error = scheduleGraph(invalid, m, s);
  assert(error.find("deadlock") != std::string::npos);
}
} // namespace

int main() {
  issueWindow();
  pipeline();
  buffers();
  Machine m;
  m.resources["copy"] = {};
  auto empty = run({}, m);
  assert(empty.makespan == 0 && empty.utilization.at("copy") == 0);
}
