# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Repeated A rows or B columns must retain their logical K panel numbers."""

import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools")
)
import aref_replay
import gemm


def run(source, *passes):
    result = subprocess.run(
        [os.environ["BUDDY_OPT"], *passes],
        input=source,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    return result


def convert(panel, order):
    return (
        f"--aref-tile-gemm=panel-k={panel}",
        "--kernel-contract-annotate",
        f"--convert-contract-to-aref=panel-k={panel} tile-m=16 tile-n=16 "
        f"pipeline=both order={order} reuse=true",
    )


def check(m, n, k, panel, layout, order):
    # Use the functional simulator for the large schedules. Python replay
    # stores the transitive closure of every task, quadratic in panel count.
    result = run(
        gemm.source(m, n, k, layout),
        *convert(panel, order),
        "--aref-simulate=check-functional=true print=true",
        "-o",
        os.devnull,
    )
    tasks = json.loads(result.stderr)["tasks"]
    tiles = defaultdict(list)
    for task in sorted(tasks, key=lambda t: t["sequence"]):
        if task["kind"] not in ("load_a", "load_b", "matmul"):
            continue
        offset = task["k"]
        assert task["panel"] * panel == offset, task
        assert task["width"] == min(panel, k - offset), task
        if task["kind"] == "matmul":
            tiles[task["m"], task["n"]].append(task["panel"])
    assert set(tiles) == {
        (i, j) for i in range((m + 15) // 16) for j in range((n + 15) // 16)
    }
    for panels in tiles.values():
        assert panels == list(range((k + panel - 1) // panel))


# The lowering switches from explicit labels to loops above 2048 matmuls.
check(16, 32, 1024, 1, "kn", "mn")
check(16, 48, 683, 1, "kn", "mn")
check(16, 32, 32800, 32, "kn", "mn")
check(32, 16, 32779, 32, "nk", "nm")

# Remove the unrolled schedule's annotations to exercise the same inference
# on a small shared-operand schedule with M/N/K tails and independent replay.
for order, shared in (("mn", "load_a"), ("nm", "load_b")):
    plan = {"m": 33, "n": 35, "k": 129, "nk": True, "init": True, "relu": False}
    source = gemm.source(33, 35, 129, "nk")
    ir = run(source, *convert(64, order)).stdout
    ir = re.sub(r"aref\.(?:m|n|panel) = \d+ : i64(?:, )?", "", ir)
    assert "aref.panel" not in ir
    report = json.loads(run(ir, "--aref-print-schedule").stderr)
    data = gemm.inputs(plan, 42)
    checks = aref_replay.validate(
        report, plan, data, gemm.reference(plan, *data)
    )
    assert checks["matched"] == 33 * 35
    assert checks["counts"][shared] < checks["counts"]["matmul"]
