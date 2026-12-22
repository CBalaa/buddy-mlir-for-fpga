# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Exercise guarded cross-tile streams and invalid generation handoffs."""

import copy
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
from bdl_stream import Program, dynamic_issues
from simulator import Machine


def compile_plan(k, policy, order):
    banks = "split" if order == "nm" else "compact"
    resident = 0 < k <= 512
    result = subprocess.run(
        [
            os.environ["BUDDY_OPT"],
            "--aref-tile-gemm",
            "--kernel-contract-annotate",
            "--convert-contract-to-aref",
            "--aref-optimize",
            f"--bdl-plan=pipeline={policy} order={order} banks={banks} resident={str(resident).lower()}",
            "--bdl-plan-verify",
            "--bdl-emit",
            "--bdl-verify",
            "--bdl-print-plan",
            "-o",
            os.devnull,
        ],
        input=gemm.source(65, 63, k, layout="nk", relu=True),
        text=True,
        capture_output=True,
    )
    assert not result.returncode, result.stderr
    plan = json.loads(result.stderr)
    assert plan["pipeline"] == policy and plan["order"] == order
    assert plan["resident"] == resident
    return plan


def check(plan):
    data = gemm.inputs(plan, 11)
    expected = gemm.reference(plan, *data)
    for limit in (0, 1, 3):
        actual, _ = Machine(plan, *data, queue_limit=limit).run()
        np.testing.assert_array_equal(actual, expected)

    issues = list(dynamic_issues(plan))
    nm = plan["order"] == "nm"
    tiles = [(i, j) for i in range(3) for j in range(2)]
    if nm:
        tiles.sort(key=lambda t: t[::-1])
    # The next tile's seed precedes the end of this tile, while the
    # current tile's activation and store run during its successor.
    for op in ("dma.store", "rvv.relu", "rvm.load"):
        coords = [(m, n) for _, m, n, i in issues if i["op"] == op]
        assert list(dict.fromkeys(coords)) == tiles
    for index, (m, n) in enumerate(tiles):
        rows = list(inspect_plan.window(plan, m, n, 0, 32))
        assert {row.panel for row in rows} >= {"out", "seed"}
        if index:
            x, y = tiles[index - 1]
            assert any(
                row.panel == "prev" and f"D[{x},{y}]" in row.args
                for row in rows
            )
        if index + 1 < len(tiles):
            x, y = tiles[index + 1]
            assert any(
                row.panel == "next" and f"C[{x},{y}]" in row.args
                for row in rows
            )
        for panel in range(plan["resources"]["k_panels"]):
            assert list(inspect_plan.window(plan, m, n, panel, 1)) == [
                row
                for row in rows
                if row.panel in ("prev", "next", "out", "seed", f"K{panel}")
            ]
    if not plan["k"]:
        return
    first, second = tiles[:2]

    def positions(op, coord, **fields):
        return [
            idx
            for idx, (_, m, n, issue) in enumerate(issues)
            if issue["op"] == op
            and (m, n) == coord
            and all(issue[key] == value for key, value in fields.items())
        ]

    first_mma = positions("rvm.mma", first)
    second_mma = positions("rvm.mma", second)
    assert positions("dma.load", second, role="C")[0] < first_mma[-1]
    prior_activation = positions("rvv.relu", first)[0]
    assert (
        second_mma[0]
        < prior_activation
        < positions("dma.store", first)[0]
        < positions("rvm.store", second)[0]
    )
    assert sum(i < prior_activation for i in second_mma) == plan.get(
        "retire_at", 1
    )
    if plan["resources"]["k_panels"] > 1:
        prefetch = positions("dma.load", first, role="A", panel=1)[0]
        assert (prefetch < first_mma[0]) == (plan["pipeline"] == "both")


def reject(plan, reason):
    for limit in (0, 1, 3):
        try:
            Machine(plan, *gemm.inputs(plan, 11), queue_limit=limit).run()
        except ValueError as err:
            assert reason in str(err), err
        else:
            raise AssertionError(f"queue {limit} missed {reason}")


for policy in ("inter", "both"):
    for order in ("mn", "nm"):
        for k in (0, 31, 257, 1601):
            plan = compile_plan(k, policy, order)
            check(plan)

# In the last configuration, panel 0 of the next tile is issued by a
# guarded block. Change just that one operand to the wrong DDR generation.
altered = copy.deepcopy(plan)
stream = Program(altered)
part = next(part for part in stream.sections if part.delta == 1)
load = next(
    i for i in stream.program[part.begin : part.end] if i["role"] == "A"
)
load["panel"] = 1
reject(altered, "SPM generation")

# A missing delayed writeback must fail even if another generation
# previously initialized every byte in that slot.
altered = copy.deepcopy(plan)
part = next(part for part in Program(altered).sections if part.delta == 2)
del altered["program"][part.begin - 1 : part.end + 1]
reject(altered, "missing final DMA completion")

# Omitting a load from the repeated pair could read a stale M register.
# The slot must stay Consuming until every expected microtile has retired.
altered = copy.deepcopy(plan)
part = next(part for part in Program(altered).sections if part.repeat)
idx = next(
    idx
    for idx in range(part.begin, part.end)
    if altered["program"][idx]["op"] == "rvm.load"
)
del altered["program"][idx]
reject(altered, "SPM overwrite before last reader return")

# D(t) is still live at the end of iteration t. Skipping its consumer
# must prevent D(t+2) from overwriting the same ping-pong slot.
altered = copy.deepcopy(plan)
for part in reversed(Program(altered).sections):
    if part.delta == -1:
        del altered["program"][part.begin - 1 : part.end + 1]
reject(altered, "SPM overwrite before last reader return")

altered = copy.deepcopy(plan)
part = next(part for part in Program(altered).sections if part.delta == -1)
idx = next(
    idx
    for idx in range(part.begin, part.end)
    if altered["program"][idx]["op"] == "rvv.fence"
)
del altered["program"][idx]
reject(altered, "DMA before RVV completion")

altered = copy.deepcopy(plan)
del altered["program"][part.end]
reject(altered, "invalid BDL tile.begin")
