// RUN: c++ -std=c++17 -I%S/../../midend/include %s -o %t \
// RUN: %S/../../midend/lib/Conversion/ConvertContractToARef/ARefMachine.cpp
// RUN: %t
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
// Hand-computed strict in-order issue times, static list reordering,
// multi-issuer concurrency, and 4-state channel protocol traces.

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

Node state(std::string kind, int64_t source, std::vector<int64_t> deps = {},
           int64_t gen = 0, int64_t readers = 2) {
  Node n = task("", deps);
  n.buffer = "slot";
  n.kind = kind;
  n.source = source;
  n.generation = gen;
  n.readers = readers;
  return n;
}

Schedule runStatic(const Graph &g, const Machine &m) {
  Schedule s;
  assert(scheduleGraphStatic(g, m, s).empty());
  Schedule replayed;
  assert(simulateOrderedStreams(g, m, s.streams, replayed).empty());
  assert(replayed.makespan == s.makespan);
  return s;
}

Schedule runOrdered(const Graph &g, const Machine &m,
                    const std::map<std::pair<std::string, int64_t>,
                                   std::vector<int64_t>> &streams) {
  Schedule s;
  assert(simulateOrderedStreams(g, m, streams, s).empty());
  return s;
}

void inOrderAndStaticScheduling() {
  // Task 0 on "a" (latency 9); Task 1 on "b" depends on Task 0; Task 2 on "b"
  // has no dependencies.
  Graph g{{task("a"), task("b", {0}), task("b")}};
  Machine m;
  m.resources["a"].latency = 9;
  Resource &b = m.resources["b"];
  b.latency = 3;

  // 1. Un-reordered single-issuer stream {1, 2}: Task 1 blocks at head-of-line
  // until tick 9, forcing ready Task 2 to wait until tick 10 (makespan = 13).
  Schedule hol = runOrdered(g, m, {{{"a", 0}, {0}}, {{"b", 0}, {1, 2}}});
  assert(hol.criticalPath == 12 && hol.makespan == 13);
  assert(hol.placements[1].dispatch == 0);
  assert(hol.placements[1].issue == 9);
  assert(hol.placements[2].issue == 10);
  assert(hol.stalls.at("b.dependency") == 9);

  // 2. Static list scheduler places ready Task 2 ahead of blocked Task 1 on the
  // same strictly in-order issuer ({2, 1}), achieving makespan = 12 without
  // OoO!
  Schedule stat = runStatic(g, m);
  assert(stat.streams.at({"b", 0}) == std::vector<int64_t>({2, 1}));
  assert(stat.placements[2].issue == 0 && stat.placements[1].issue == 9);
  assert(stat.makespan == 12);

  // 3. Multi-issuer concurrency: Task 1 on issuer 0 blocks until tick 9, while
  // Task 2 on issuer 1 issues immediately at tick 0!
  b.numIssuers = 2;
  b.numUnits = 2;
  Schedule multi =
      runOrdered(g, m, {{{"a", 0}, {0}}, {{"b", 0}, {1}}, {{"b", 1}, {2}}});
  assert(multi.placements[2].issuer == 1 && multi.placements[2].issue == 0);
  assert(multi.placements[1].issuer == 0 && multi.placements[1].issue == 9);
  assert(multi.makespan == 12);

  // 4. FIFO depth = 1 and maxInflight = 1 backpressure on single issuer {1, 2}.
  b.numIssuers = 1;
  b.numUnits = 1;
  b.queueDepth = 1;
  Schedule fifo = runOrdered(g, m, {{{"a", 0}, {0}}, {{"b", 0}, {1, 2}}});
  assert(fifo.stalls.at("b.fifo") == 9 && fifo.placements[2].dispatch == 10);

  b.queueDepth = 8;
  b.maxInflight = 1;
  Schedule serial = runOrdered(g, m, {{{"a", 0}, {0}}, {{"b", 0}, {1, 2}}});
  assert(serial.stalls.at("b.inflight") == 12);
  assert(serial.placements[2].dispatch == 12 && serial.makespan == 15);
}

void pipeline() {
  Graph g{{task("a"), task("a"), task("a"), task("a")}};
  Machine m;
  Resource &a = m.resources["a"];
  a.latency = 8;
  a.initiationInterval = 2;
  Schedule s = runStatic(g, m);
  assert(s.makespan == 14 && s.criticalPath == 8 && s.throughputBound == 8);
  assert(s.utilization.at("a") == 1 && s.throughput.at("a") == 8.0 / 14);
  for (int j = 0; j < 4; ++j) {
    assert(s.placements[j].dispatch == j);
    assert(s.placements[j].start == 2 * j);
  }

  a.numUnits = 2;
  a.numIssuers = 2;
  Schedule two = runStatic(g, m);
  assert(two.makespan == 10 && two.placements[1].issuer == 1);
  assert(two.placements[0].unit != two.placements[1].unit);

  a.numIssuers = 1;
  a.issueWidth = 2;
  Schedule wide = runStatic(g, m);
  assert(wide.makespan == 10 && wide.placements[1].issuer == 0);
  a.issueWidth = 1;

  a.numUnits = 1;
  a.rate = 32;
  for (auto &t : g.nodes)
    t.work = 129;
  // 5 transfer cycles, plus 8 cycles of pipeline latency.
  Schedule paced = runStatic(g, m);
  assert(paced.placements[1].start == 5 && paced.placements[0].end == 13);
  assert(paced.makespan == 28 && paced.throughputBound == 20);
  assert(paced.throughput.at("a") == 4.0 * 129 / (32 * 28));
  a.latency = std::numeric_limits<int64_t>::max();
  assert(!scheduleGraphStatic(g, m, s).empty());
}

void independentStorerQueues() {
  Machine m;
  Resource &copy = m.resources["copy"];
  copy.numStorers = 1;
  copy.initiationInterval = 4;
  copy.latency = 4;
  m.resources["matrix"].latency = 6;
  Graph g{{task("matrix"), task("copy", {0}), task("copy"), task("copy")}};
  g.nodes[1].kind = "store";
  // A waiting writeback neither blocks the loader nor gains a second unit.
  Schedule s = runStatic(g, m);
  assert(s.streams.at({"copy", 0}) == std::vector<int64_t>({2, 3}));
  assert(s.streams.at({"copy", 1}) == std::vector<int64_t>({1}));
  assert(s.placements[1].dispatch == 0 && s.placements[1].issue == 8);
  assert(s.placements[2].issue == 0 && s.placements[3].issue == 4);
  assert(s.placements[1].unit == s.placements[2].unit);
  assert(s.makespan == 12 && s.throughputBound == 12);

  auto streams = s.streams;
  streams.erase({"copy", 1});
  streams[{"copy", 0}].push_back(1);
  assert(!simulateOrderedStreams(g, m, streams, s).empty());
  streams[{"copy", 0}] = {2};
  streams[{"copy", 1}] = {1, 3};
  assert(!simulateOrderedStreams(g, m, streams, s).empty());

  // A second ready load cannot use the storer queue, even if a unit is free.
  Graph mix{{task("copy"), task("copy"), task("copy"), task("copy")}};
  mix.nodes[2].kind = mix.nodes[3].kind = "store";
  copy.numUnits = 4;
  s = runStatic(mix, m);
  assert(s.placements[0].issue == 0 && s.placements[1].issue == 1);
  assert(s.placements[2].issue == 0 && s.placements[3].issue == 1);
  copy.numStorers = copy.numIssuers = 2;
  s = runStatic(mix, m);
  for (int i = 0; i < 4; ++i)
    assert(s.placements[i].issue == 0 && s.placements[i].issuer == i);

  copy.numStorers = std::numeric_limits<int64_t>::max();
  assert(!m.validate().empty());
}

void buffersAndModify() {
  Machine m;
  m.resources["a"].latency = 8;
  m.resources["b"].latency = 3;
  // Multi-reader slot: second reader acquires after first reader has returned.
  Graph g{{state("reserve", 0), task("a", {0}), task("b", {0}),
           state("publish", 0, {1, 2}), state("acquire", 1, {3}),
           task("b", {4}), state("release", 1, {5}), task("a", {6}),
           state("acquire", 2, {3, 7}), task("a", {8}),
           state("release", 2, {9})}};
  Schedule s = runStatic(g, m);
  assert(s.placements[2].issue < s.placements[1].end);
  assert(s.placements[3].issue == 8 && s.placements[4].issue == 8);
  assert(s.placements[6].issue == 11 && s.placements[8].issue == 19);

  // Transient lack of active readers at tick 11 must not make the slot Empty:
  // a reserve depending only on reader 1's return (node 6) still waits until
  // reader 2 returns at tick 27.
  Graph delayed = g;
  delayed.nodes.push_back(state("reserve", 0, {6}, /*gen=*/1, /*readers=*/1));
  delayed.nodes.push_back(task("a", {11}));
  delayed.nodes.push_back(
      state("publish", 0, {11, 12}, /*gen=*/1, /*readers=*/1));
  delayed.nodes.push_back(state("acquire", 3, {13}, /*gen=*/1, /*readers=*/1));
  delayed.nodes.push_back(task("b", {14}));
  delayed.nodes.push_back(
      state("release", 3, {14, 15}, /*gen=*/1, /*readers=*/1));
  Schedule sd = runStatic(delayed, m);
  assert(sd.placements[11].issue == 27);

  // Without reader 2 returning, reserving gen 1 deadlocks on Consuming slot.
  Graph invalid = g;
  invalid.nodes.resize(7);
  invalid.nodes.push_back(state("reserve", 0, {6}, /*gen=*/1));
  auto error = scheduleGraphStatic(invalid, m, s);
  assert(!error.empty());

  // Dependency cycle must be rejected cleanly.
  invalid = g;
  invalid.nodes[0].deps = {10};
  error = scheduleGraphStatic(invalid, m, s);
  assert(!error.empty());

  // 4-state in-place generation upgrade via modify_enter (gen 0 -> gen 1).
  Node mod = state("modify_enter", 0, {2}, /*gen=*/1, /*readers=*/1);
  mod.fromGeneration = 0;
  Graph gm{{state("reserve", 0, {}, 0, 1), task("a", {0}),
            state("publish", 0, {0, 1}, 0, 1), mod, task("b", {3}),
            state("publish", 0, {3, 4}, 1, 1), state("acquire", 1, {5}, 1, 1),
            task("a", {6}), state("release", 1, {6, 7}, 1, 1)}};
  Schedule sm = runStatic(gm, m);
  assert(sm.placements[3].issue == 8 && sm.placements[5].issue == 11);
  assert(sm.makespan == 19);

  // modify_enter with wrong fromGeneration must fail.
  Graph badMod = gm;
  badMod.nodes[3].fromGeneration = 2;
  assert(!scheduleGraphStatic(badMod, m, s).empty());
}
} // namespace

int main() {
  inOrderAndStaticScheduling();
  pipeline();
  independentStorerQueues();
  buffersAndModify();
  Machine m;
  m.resources["copy"].numStorers = 1;
  auto empty = runStatic({}, m);
  assert(empty.makespan == 0 && empty.utilization.at("copy") == 0);
}
