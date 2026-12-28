# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check opt-in physical pipelining on the emitted E6 stream."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools")
)
import gemm
from simulator import Machine


def run(source, *passes, error=None):
    result = subprocess.run(
        [os.environ["BUDDY_OPT"], *passes],
        input=source,
        text=True,
        capture_output=True,
    )
    if error:
        assert result.returncode == 1 and error in result.stderr, result.stderr
    else:
        assert result.returncode == 0, result.stderr
    return result


def scheduled(policy, k=257, relu=True):
    return run(
        gemm.source(65, 33, k, "nk", "separate", relu),
        "--aref-tile-gemm=panel-k=64",
        "--kernel-contract-annotate",
        f"--convert-contract-to-aref=pipeline={policy}",
        "--aref-verify",
    ).stdout


def emit(ir, flag, choice=None):
    if choice:
        flag += f" sw-pipeline={choice}"
    result = run(ir, flag, "--bdl-plan-verify", "--bdl-emit", "--bdl-verify")
    reread = run(result.stdout, "--bdl-verify", "--bdl-print-plan")
    return result.stdout, json.loads(reread.stderr)


def check(plan):
    data = gemm.inputs(plan, 7)
    expected = gemm.reference(plan, *data)
    for limit in (0, 1, 3):
        actual, _ = Machine(plan, *data, queue_limit=limit).run()
        np.testing.assert_array_equal(actual, expected)


# Five K panels exercise the compact loop, slot reuse and all three tails.
# Only E0 bind and the two producers may move across the C handshake.
intra = scheduled("intra")
mapper = "--bdl-map=tile-k=64"
for flag in (mapper, "--bdl-plan=tile-k=64"):
    original = emit(intra, flag)
    assert emit(intra, flag, "off") == original
    bdl, plan = emit(intra, flag, "early")
    ops = original[1]["program"]
    start = next(
        i
        for i, op in enumerate(ops)
        if op["op"] == "event.bind" and op["id"] == 0
    )
    assert ops[3]["op"] == "event.wait" and ops[3]["id"] == 1
    assert {op["role"] for op in ops[start + 1 : start + 3]} == {"A", "B"}
    assert plan["program"] == (
        ops[:3] + ops[start : start + 3] + ops[3:start] + ops[start + 3 :]
    )
    check(plan)

run(
    bdl.replace("    bdl.event.ack <id = 1>\n", "", 1),
    "--bdl-verify",
    error="incomplete event handshake",
)

# The ReLU and D submission move as one group. E3 is still acknowledged
# after all eight MMAs in the first physical panel of the successor tile.
cross = scheduled("both")
baseline = emit(cross, mapper)
assert emit(cross, mapper, "off") == baseline
for choice, point in (("early", 1), ("middle", 4), ("late", 8)):
    bdl, plan = emit(cross, mapper, choice)
    assert plan["retire_at"] == point
    assert plan["stats"] == baseline[1]["stats"]
    ops = plan["program"]
    for name, count in (
        ("rvv.relu", point),
        ("dma.store", point),
        ("event.wait", 8),
    ):
        end = next(
            i
            for i, op in enumerate(ops)
            if op["op"] == name and (name != "event.wait" or op["id"] == 3)
        )
        assert sum(op["op"] == "rvm.mma" for op in ops[:end]) == count
    check(plan)

run(
    bdl.replace("retire_at = 8 :", "retire_at = 1 :"),
    "--bdl-verify",
    error="previous writeback disagrees with retire_at",
)

# 64x64 exceeds the Acc budget. Resolve the midpoint again after retiling.
_, smaller = emit(cross, f"{mapper} tile-m=64 tile-n=64", "middle")
assert smaller["tm"] * smaller["tn"] == 32 * 64
assert smaller["retire_at"] == 8
check(smaller)

# With a deferred drain the E2 handshake and next prefetch move with
# submission. Check stripe handoff when only one input needs reloading.
single = scheduled("inter", 63, False)
deferred = "tile-k=64 event-consumer=rvv defer-drain=true"
for flag in (f"--bdl-map={deferred}", f"--bdl-plan=pipeline=inter {deferred}"):
    _, plan = emit(single, flag, "middle")
    assert plan["resident"] and plan["retire_at"] == 4
    check(plan)

run(cross, "--bdl-map=sw-pipeline=invalid", error="expected sw-pipeline")
run(
    single,
    f"--bdl-map=sw-pipeline=early {deferred} drain-at=1",
    error="sw-pipeline conflicts with independent transfer positions",
)
for ir in (scheduled("serial"), scheduled("both", 0)):
    assert emit(ir, mapper, "early") == emit(ir, mapper)
