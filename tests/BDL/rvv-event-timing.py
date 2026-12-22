# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Exercise the two event consumers on exactly the same physical program."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples/BDLv1Mini/tools")
)
import gemm
import inspect_plan
from bdl_stream import Program
from physical_timing import simulate
from simulator import Machine


def build(k, options=""):
    result = subprocess.run(
        [
            os.environ["BUDDY_OPT"],
            "--aref-tile-gemm",
            "--kernel-contract-annotate",
            "--convert-contract-to-aref",
            "--aref-optimize",
            f"--bdl-plan=pipeline=both mode=double-buffer {options}".rstrip(),
            "--bdl-plan-verify",
            "--bdl-emit",
            "--bdl-verify",
            "--bdl-print-plan",
            "-o",
            os.devnull,
        ],
        input=gemm.source(65, 33, k, layout="nk", initial="separate"),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(result.stderr)


def reject(plan, reason):
    for run in (
        lambda: simulate(plan),
        lambda: Machine(plan, *gemm.inputs(plan, 3)).run(),
    ):
        try:
            run()
        except ValueError as err:
            assert reason in str(err), err
        else:
            raise AssertionError(f"missed {reason}")


for k in (256, 257, 1025):
    baseline = build(k)
    assert baseline.get("event_consumer", "rvm") == "rvm"
    plan = build(k, "event-consumer=rvv")
    assert plan["event_consumer"] == "rvv"
    assert plan["program"] == baseline["program"]
    data = gemm.inputs(plan, 3)
    oracle = gemm.reference(plan, *data)
    for limit in (0, 1, 3):
        output, counts = Machine(plan, *data, queue_limit=limit).run()
        np.testing.assert_array_equal(output, oracle)
        assert counts["rvv_inquires"] == counts["sync"] == plan["stats"]["sync"]

    # RVV control operations use the vector queue, but do not add ReLU work.
    trace = simulate(plan)
    tasks, metrics = trace["tasks"], trace["metrics"]
    assert metrics["peak_inflight"]["vector"] == 1
    assert (
        metrics["valid_work"]["vector"] == metrics["busy_cycles"]["vector"] == 0
    )
    assert metrics["makespan"] == metrics["dispatcher_busy_cycles"] + sum(
        metrics["stalls"][key]
        for key in ("dispatcher_ack", "dispatcher_fence", "fifo", "inflight")
    )
    assert all(
        tasks[dep]["end"] <= t["start"] for t in tasks for dep in t["deps"]
    )
    for i, t in enumerate(tasks):
        if t["kind"] == "event.wait":
            clear, ack, unbind = tasks[i + 1 : i + 4]
            assert all(x["resource"] == "vector" for x in (t, clear, ack))
            assert t["end"] <= clear["start"] < clear["end"] <= ack["start"]
            assert ack["end"] < ack["shift_end"] == unbind["dispatch"]
            assert all(tasks[j]["end"] <= t["trigger"] for j in t["wait_for"])
            if t["event"] == 2:
                assert tasks[i - 1]["kind"] == "rvm.arrive"
                assert tasks[i - 1]["resource"] == "matrix"
                assert t["wait_for"] == [i - 1]
            else:
                assert all(tasks[j]["resource"] == "vector" for j in t["deps"])
    rows = list(inspect_plan.window(plan, 0, 0, 0, 1))
    assert any("v.inquire" in row.args for row in rows)
    if k == 256:
        # The E3 observation of the preceding D writeback need not retire
        # this tile's preceding matrix instructions.
        assert any(
            t["kind"] == "event.wait"
            and t["event"] == 3
            and t["start"] < tasks[i - 1]["end"]
            for i, t in enumerate(tasks)
        )
        original = simulate(baseline)
        assert all(
            t["resource"] == "matrix"
            for t in original["tasks"]
            if t["kind"] == "event.wait"
        )
        # With an extra queue credit, the query can be dispatched before
        # the clear completes. The shift must still wait for the response.
        delayed = simulate(
            plan,
            {"event_latency": 4, "resources": {"vector": {"max_inflight": 3}}},
        )
        assert delayed["metrics"]["stalls"]["dispatcher_ack"] > 0
        assert all(
            t["shift_end"] > t["end"]
            for t in delayed["tasks"]
            if t["kind"] == "event.ack"
        )
    if k == 1025:
        # An E0 vector wait cannot release pending matrix reads, even if
        # they completed early under one particular FIFO configuration.
        ops = plan["program"]
        pos = next(i for i, op in enumerate(ops) if op["op"] == "rvm.arrive")
        damaged = dict(plan, program=ops[: pos - 1] + ops[pos + 5 :])
        reject(damaged, "DMA")

for overrides in (
    {"mode": "merge-ab-drain"},
    {"mode": "serial"},
    {"relu": True},
    {"pipeline": "serial"},
    {"pipeline": "intra"},
    {"pipeline": None},
):
    reject(
        dict(plan, **overrides),
        "requires cross-tile double-buffer without ReLU",
    )
reject(dict(plan, event_consumer="unknown"), "unknown event consumer")
reject(dict(plan, defer_drain=True), "requires single-panel RVV")

deferred = build(256, "event-consumer=rvv defer-drain=true")
assert deferred["defer_drain"]
reject(dict(deferred, event_consumer="rvm"), "requires single-panel RVV")
reject(dict(deferred, defer_drain=False), "handshake")

data = gemm.inputs(deferred, 3)
oracle = gemm.reference(deferred, *data)
for limit in (0, 1, 3):
    output, counts = Machine(deferred, *data, queue_limit=limit).run()
    np.testing.assert_array_equal(output, oracle)
    assert counts["rvv_inquires"] == counts["sync"] == deferred["stats"]["sync"]

stream = Program(deferred)
tasks = simulate(deferred)["tasks"]
drains = [t for t in tasks if t["kind"] == "event.wait" and t["event"] == 2]
assert len(drains) == stream.total
for tile, wait in enumerate(drains):
    (arrival,) = wait["wait_for"]
    producer = tasks[arrival]
    assert producer["kind"] == "rvm.arrive"
    assert (producer["m"], producer["n"]) == stream.coordinates(tile)
    assert (wait["m"], wait["n"]) == stream.coordinates(tile)
    gap = tasks[arrival + 1 : wait["id"]]
    if tile + 1 == stream.total:
        assert not gap
    else:
        assert [t["event"] for t in gap if t["kind"] == "event.wait"] == [1, 0]
        assert gap[-1]["kind"] == "rvm.mma"
        assert sum(t["kind"] == "rvm.mma" for t in gap) == deferred["retire_at"]
        assert all(
            (t["m"], t["n"]) == stream.coordinates(tile + 1) for t in gap
        )
        assert not any(t["kind"].startswith("dma.") for t in gap)

# Moving the prefetch of t+2 ahead of t's drain can overwrite a live slot.
ops = deferred["program"]
prior = next(
    s for s in stream.sections if s.delta == -1 and ops[s.begin]["id"] == 2
)
prefetch = next(s for s in stream.sections if s.delta == 1)
assert prior.end + 2 == prefetch.begin
early = (
    ops[: prior.begin - 1]
    + ops[prefetch.begin - 1 : prefetch.end + 1]
    + ops[prior.begin - 1 : prior.end + 1]
    + ops[prefetch.end + 1 :]
)
reject(dict(deferred, program=early), "DMA before E2")

# Acknowledging tile 0 must not retire tile 1's reads of the same resident B.
# Redirect the previous tile's store to that slot after E2 to expose any
# accidental release, even if the FIFO would have completed the reads.
assert deferred["resident"] and stream.stationary == "B"
b_addr = next(
    x["addr"] for x in ops if x["op"] == "dma.load" and x["role"] == "B"
)
store = next(i for i, x in enumerate(ops) if x["op"] == "dma.store")
damaged = ops.copy()
damaged[store] = dict(ops[store], addr=b_addr)
reject(dict(deferred, program=damaged), "DMA")

# The final tile has no successor to acknowledge its E2.
last = next(s for s in stream.sections if s.delta == 2)
reject(
    dict(deferred, program=ops[: last.begin] + ops[last.begin + 4 :]),
    "DMA before E2",
)
