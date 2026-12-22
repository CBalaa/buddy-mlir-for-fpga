# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Replay the ideal schedule directly, including shared and combined channels."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools")
)
import aref_replay
import gemm


def schedule(m, n, k, pipeline, order, layout, initial, relu, combine=True):
    plan = {
        "m": m,
        "n": n,
        "k": k,
        "nk": layout != "kn",
        "init": initial != "zero",
        "relu": relu,
    }
    text = gemm.source(m, n, k, layout, initial, relu)
    cmd = [
        os.environ["BUDDY_OPT"],
        "--aref-tile-gemm=panel-k=64",
        "--kernel-contract-annotate",
        "--convert-contract-to-aref",
        "--aref-canonicalize",
        *(["--aref-combine"] if combine else []),
        "--aref-reuse",
        f"--aref-schedule=pipeline={pipeline} order={order}",
        "--aref-schedule-verify",
        "--aref-print-schedule",
        "-o",
        os.devnull,
    ]
    result = subprocess.run(cmd, input=text, text=True, stderr=subprocess.PIPE)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stderr)
    data = gemm.inputs(plan, 42)
    expected = gemm.reference(plan, *data)
    # JSON array position and graph IDs need not be chronological.
    report["tasks"].reverse()
    checks = aref_replay.validate(report, plan, data, expected)
    assert checks["matched"] == m * n
    tiles = ((m + 31) // 32) * ((n + 31) // 32)
    assert checks["tiles"] == tiles
    assert checks["counts"].get("matmul", 0) == tiles * ((k + 63) // 64)
    assert checks["counts"].get("relu", 0) == (tiles if relu else 0)
    return report, plan, data, expected, checks


for pipeline in ("serial", "intra", "inter", "both"):
    for order in ("mn", "nm"):
        shared = "load_a" if order == "mn" else "load_b"
        for combined in (False, True):
            args = schedule(
                65, 35, 193, pipeline, order, "nk", "separate", True, combined
            )
            counts = args[-1]["counts"]
            if pipeline in ("inter", "both"):
                assert counts[shared] < counts["matmul"]
            else:
                assert counts[shared] == counts["matmul"]

schedule(17, 19, 0, "inter", "nm", "kn", "zero", True)
schedule(0, 19, 17, "both", "nm", "nk", "inplace", False)
schedule(16, 16, 32, "intra", "nm", "strided", "zero", False)
report, plan, data, expected, _ = schedule(
    33, 35, 129, "both", "nm", "kn", "inplace", False
)


def reject(kind, reason, **fields):
    bad = copy.deepcopy(report)
    task = next(t for t in bad["tasks"] if t["kind"] == kind)
    task.update(fields)
    try:
        aref_replay.validate(bad, plan, data, expected)
    except ValueError as error:
        assert reason in str(error), error
    else:
        raise AssertionError(f"missed {reason}")


reject("matmul", "unknown or retired operand", input_a=-1)
reject("matmul", "out-of-order K panel", k=-1)
reject("publish", "publication without completed writes", deps=[])
reject("acquire", "wrong generation", generation=-1)
reject("release", "return without a completed read", deps=[])
reject("reserve", "missing readers", readers=0)
reject("store", "invalid output slice", cols=999)
reject("store", "unmet dependency", deps=[-1])
reject("await", "unawaited output store", deps=[])

# The first shared return cannot release the slot, even if no other
# reader has acquired it yet.
returned = next(
    event
    for event in report["states"]
    if event["kind"] == "release" and event["remaining"] > 0
)
assert returned["state"] == "Consuming"
returned["state"] = "Empty"
try:
    aref_replay.validate(report, plan, data, expected)
except ValueError as error:
    assert "inconsistent buffer timeline" in str(error), error
else:
    raise AssertionError("missed early transition to Empty")
