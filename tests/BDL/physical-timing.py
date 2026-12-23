# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Verify physical-model timing against generated BDL streams."""

import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples/BDLv1Mini/tools")
)
import gemm
from mapping import analyze
from physical_timing import simulate


def build(m, n, k, options, relu=False):
    result = subprocess.run(
        [
            os.environ["BUDDY_OPT"],
            "--aref-tile-gemm",
            "--kernel-contract-annotate",
            "--convert-contract-to-aref",
            "--aref-verify",
            f"--bdl-plan={options}",
            "--bdl-emit",
            "--bdl-verify",
            "--bdl-print-plan",
            "-o",
            os.devnull,
        ],
        text=True,
        input=gemm.source(m, n, k, relu=relu),
        capture_output=True,
        check=True,
    )
    return json.loads(result.stderr)


def check(plan, config=None):
    report = simulate(plan, config)
    metrics, tasks = report["metrics"], report["tasks"]
    assert metrics["offline_estimate"] and not metrics["board_run"]
    m, n, k = plan["m"], plan["n"], plan["k"]
    assert metrics["valid_work"]["matrix"] == m * n * k
    assert metrics["valid_work"]["vector"] == m * n * plan["relu"]
    assert (
        metrics["valid_dma_bytes"]["C"]
        == metrics["valid_dma_bytes"]["D"]
        == m * n * 4
    )
    ticks = metrics["makespan"]
    assert ticks >= max(metrics["critical_path"], metrics["throughput_bound"])
    assert (
        metrics["task_count"] == len(tasks) and not metrics["tasks_truncated"]
    )
    assert all(
        plan["stats"][key] == metrics[key]
        for key in ("dma_bytes", "mma", "sync")
    )
    stalls = metrics["stalls"]
    assert ticks == metrics["dispatcher_busy_cycles"] + sum(
        stalls[key]
        for key in ("dispatcher_ack", "dispatcher_fence", "fifo", "inflight")
    )
    for key in ("utilization", "throughput_utilization"):
        assert all(0 <= v <= 1 for v in metrics[key].values())
    for name, value in metrics["valid_throughput_utilization"].items():
        assert 0 <= value <= metrics["throughput_utilization"][name]
    for index, t in enumerate(tasks):
        assert (
            t["id"] == index
            and 0
            <= t["dispatch"]
            <= t["issue"]
            <= t["start"]
            < t["end"]
            <= ticks
        )
        assert all(tasks[d]["end"] <= t["start"] for d in t["deps"])
        if t["kind"] == "event.wait":
            assert all(
                tasks[d]["end"] <= t["trigger"] < t["end"]
                for d in t["wait_for"]
            )
    # Count the interval union independently at each cycle on these small examples.
    for resource, kinds in {
        "matrix": {"rvm.mma"},
        "vector": {"rvv.relu"},
        "copy": {"dma.load", "dma.store"},
    }.items():
        active = set()
        for t in tasks:
            if t["kind"] in kinds:
                active.update(range(t["start"], t["end"]))
        assert len(active) == metrics["busy_cycles"][resource]
    generations = defaultdict(list)
    for s in report["states"]:
        assert tasks[s["id"]]["buffer"] == s["buffer"]
        generations[s["buffer"], s["generation"]].append(s)
    for events in generations.values():
        assert [s["state"] for s in events] == [
            "Producing",
            "Full",
            "Consuming",
            "Empty",
        ]
        assert [s["time"] for s in events] == sorted(s["time"] for s in events)
        assert events[-1]["readers"] == 0
    return report


# The first wait enters the matrix queue while the seed DMA is in flight.
# The dispatcher can still submit the clear and issue a blocking ack.
small = build(16, 16, 32, "mode=serial tile-m=16 tile-n=16 tile-k=32")
r = check(small)
dma, wait, clear, ack, unbind = r["tasks"][2:7]
assert dma["role"] == "C" and dma["end"] - dma["start"] == 4 + 1024 // 32
assert wait["start"] < clear["dispatch"] < ack["dispatch"] < dma["end"]
assert clear["start"] == wait["end"] and wait["trigger"] == dma["end"]
assert unbind["dispatch"] == ack["end"] == clear["end"] + 1
assert (
    r["metrics"]["busy_cycles"]["matrix"] == 17
)  # 8192 MACs at 512/cycle, latency 1
assert r["metrics"]["busy_cycles"]["copy"] == 108  # C, A+B overlapped, D
assert r["metrics"]["makespan"] == 215

split = build(32, 32, 768, "mode=double-buffer")
compact = build(32, 32, 768, "mode=double-buffer banks=compact")
normal = check(split)["metrics"]
assert check(compact)["metrics"]["stalls"]["bank"] > 0
assert (
    check(compact, {"bank_conflicts": False})["metrics"]["makespan"]
    == normal["makespan"]
)
narrow = check(split, {"resources": {"matrix": {"queue_depth": 1}}})["metrics"]
assert narrow["peak_queued"]["matrix"] == 1 and narrow["stalls"]["fifo"] > 0
limited = check(split, {"resources": {"matrix": {"max_inflight": 1}}})[
    "metrics"
]
assert (
    limited["peak_inflight"]["matrix"] == 1
    and limited["stalls"]["inflight"] > 0
)
assert limited["makespan"] > normal["makespan"]
bounded = simulate(split, {"trace_limit": 3})
assert bounded["metrics"]["makespan"] == normal["makespan"]
assert len(bounded["tasks"]) == 3 and bounded["metrics"]["tasks_truncated"]

# Compare actual modeled execution intervals. Submission order alone cannot
# show whether a FIFO, a dependency or a synchronous ACK erased the overlap.
intra = {("dma.load", True)}
inter = {("dma.load", False), ("rvv.relu", False), ("dma.store", False)}
for pipeline, expected in (
    ("serial", set()),
    ("intra", intra),
    ("inter", inter),
    ("both", intra | inter),
):
    plan = build(64, 64, 768, f"pipeline={pipeline} resident=false", relu=True)
    tasks = simulate(plan)["tasks"]
    dots = [t for t in tasks if t["kind"] == "rvm.mma"]
    overlaps = {
        (t["kind"], (t["m"], t["n"]) == (dot["m"], dot["n"]))
        for t in tasks
        if t["kind"] in ("dma.load", "dma.store", "rvv.relu")
        for dot in dots
        if t["start"] < dot["end"] and dot["start"] < t["end"]
    }
    assert overlaps == expected, (pipeline, overlaps)

# Stationary A/B keeps one generation alive across all three inner tiles.
for order, role in (("mn", "A"), ("nm", "B")):
    report = check(
        build(
            65, 67, 257, f"pipeline=both order={order} resident=true", relu=True
        )
    )
    assert report["metrics"]["work"]["vector"] == 9 * 32 * 32
    assert (
        len(
            [
                t
                for t in report["tasks"]
                if t["kind"] == "dma.load" and t["role"] == role
            ]
        )
        == 6
    )
    assert {
        s["readers"]
        for s in report["states"]
        if s["state"] == "Producing" and s["buffer"][0] == role
    } == {3 * 2 * 8}
    assert report["metrics"]["stalls"]["dispatcher_fence"] > 0

check(build(65, 19, 0, "pipeline=inter", relu=True))
check(build(49, 41, 1025, "pipeline=both"))
assert check(build(0, 3, 7, "mode=serial"))["metrics"]["makespan"] == 0

# Change all three physical tile dimensions and the resident direction.
# Each transfer maps through its consumers even when the ideal issuer
# loaded the operand once for an entire reuse window.
ideal = json.loads(
    subprocess.run(
        [
            os.environ["BUDDY_OPT"],
            "--aref-tile-gemm=panel-k=67",
            "--kernel-contract-annotate",
            "--convert-contract-to-aref=pipeline=both order=nm panel-k=67 tile-m=25 tile-n=13",
            "--aref-verify",
            "--aref-print-schedule",
            "-o",
            os.devnull,
        ],
        input=gemm.source(65, 67, 257, relu=True),
        text=True,
        capture_output=True,
        check=True,
    ).stderr
)
plan = build(65, 67, 257, "pipeline=both order=mn resident=true", relu=True)
physical = simulate(plan)
result = analyze(ideal, physical, plan)
assert (
    result["comparable"]
    and result["efficiency"]
    == ideal["metrics"]["makespan"] / physical["metrics"]["makespan"]
)
assert result["retile"]["changed"]
assert result["losses"]["padding"]["matrix"] == 96 * 96 * 512 - 65 * 67 * 257
assert result["losses"]["reload_bytes"] == {"A": 0, "B": 2 * 67 * 257}
sources = {t["id"]: t["kind"] for t in ideal["tasks"] if t["resource"]}
matched = set()
for row in result["projection"]:
    r0, r1, c0, c1, k0, k1 = row["region"]
    if not row["source_ids"]:
        assert row["kind"] == "matmul" and (r0 == r1 or c0 == c1 or k0 == k1)
    for ident in row["source_ids"]:
        assert sources[ident] == row["kind"]
        matched.add(ident)
assert matched == sources.keys()
assert any(
    len(r["source_ids"]) > 1
    for r in result["projection"]
    if r["kind"] == "matmul"
)
short = analyze(ideal, simulate(plan, {"trace_limit": 1}), plan)
assert (
    short["projection_truncated"]
    and short["efficiency"] == result["efficiency"]
)
ideal["machine"]["resources"]["matrix"]["num_units"] = 2
invalid = analyze(ideal, physical, plan)
assert invalid["efficiency"] is None and "matrix.num_units" in invalid["reason"]
ideal["machine"]["resources"]["matrix"]["num_units"] = 1
next(t for t in ideal["tasks"] if t["kind"] == "matmul")["work"] += 1
assert analyze(ideal, physical, plan)["reason"] == "useful work mismatch"

for options in (
    {"resources": {"copy": {"rate": 0}}},
    {"resources": {"matrix": {"num_units": 2}}},
    {"dispatcher": {"command": False}},
    {"unknown": 0},
):
    try:
        simulate(small, options)
    except ValueError:
        pass
    else:
        raise AssertionError(options)

wait = next(op for op in small["program"] if op["op"] == "event.wait")
wait["count"] += 1
try:
    simulate(small)
except ValueError as error:
    assert "deadlock" in str(error)
else:
    raise AssertionError("timing replay accepted an unissued producer")
