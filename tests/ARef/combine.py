# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Only coalesce ring handoffs when every generation is private and paired."""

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

combine = "--aref-combine"
stage = "--aref-assign-stage-phase"
verify = "--aref-verify"
lower = "--aref-lower"
functional = "--aref-simulate=check-functional=true"
load = "#aref.async_op<dma_load>"
mma = "#aref.async_op<rvm_mma>"
bundle = 'aref.role = "AB"'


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


def convert(m, n, k, layout, initial, opts="reuse=false", panel=64):
    return run(
        gemm.source(m, n, k, layout, initial, True),
        f"--aref-tile-gemm=panel-k={panel}",
        "--kernel-contract-annotate",
        f"--convert-contract-to-aref=panel-k={panel} {opts}",
        verify,
    ).stdout


def check(m, n, k, layout, initial):
    plan = {
        "m": m,
        "n": n,
        "k": k,
        "nk": layout != "kn",
        "init": initial != "zero",
        "relu": True,
    }
    data = gemm.inputs(plan, 42)
    expected = gemm.reference(plan, *data)
    before = convert(m, n, k, layout, initial)
    after = run(before, combine, verify).stdout
    assert after.count(bundle) == 1 and bundle not in before
    assert run(after, combine).stdout == after
    panels = (k + 63) // 64
    assert after.count(f"[{load}, {load}]") == panels
    assert after.count("memref.copy") == before.count("memref.copy")
    assert after.count("linalg.matmul") == before.count("linalg.matmul")
    reports = []
    for ir in (before, after):
        result = run(ir, functional, "--aref-print-schedule")
        report = json.loads(result.stderr)
        checks = aref_replay.validate(report, plan, data, expected)
        assert checks["matched"] == m * n
        reports.append(report)
    assert len(reports[0]["tasks"]) - len(reports[1]["tasks"]) == 4 * panels
    for task in reports[1]["tasks"]:
        if task["kind"] == "matmul":
            assert task["input_a"] != task["input_b"]

    lowered = run(after, stage, verify, functional, lower, verify).stdout
    assert 'count(2) {aref.barrier_role = "full", aref.role = "AB"}' in lowered
    assert 'count(1) {aref.barrier_role = "empty", aref.role = "AB"}' in lowered
    assert "!aref.token" not in lowered
    run(after, "--bdl-map", "--bdl-plan-verify", "--bdl-emit", "--bdl-verify")
    return before, after


# Equal and unequal input sizes, both DMA orders, K tail and slot reuse.
plain, combined = check(32, 32, 193, "kn", "zero")
check(17, 19, 129, "nk", "inplace")

# Above the graph expansion limit, keep the loop and the ACC iter_arg.
large = convert(2, 2, 2049, "kn", "zero", panel=1)
loop = run(large, combine, verify, functional).stdout
assert "scf.for" in loop and bundle in loop and "iter_args" in loop
assert loop.count(f"[{load}, {load}]") == 1
run(loop, stage, verify, lower, verify)

# Never pair only the private side of a shared panel. Preserve explicit
# stage operands and both rings if their depths or completion kinds differ.
shared = convert(64, 32, 128, "kn", "zero", opts="reuse=true order=nm")
interleaved = convert(64, 32, 128, "kn", "zero")
staged = run(plain, stage).stdout
mapped = run(plain, "--bdl-map").stdout
different = plain.replace("2x64x32xi8", "3x64x32xi8")
immediate = plain.replace(load, "#aref.async_op<none>", 1)
assert different != plain and "aref.buffer" in shared
for ir in (shared, interleaved, staged, mapped, different, immediate):
    assert bundle not in ir
    assert run(ir, combine, verify).stdout == ir

# The control simulator tracks task uses. Check completion cardinalities
# independently before lowering removes the channel and its tokens.
run("module { func.func @ordinary() { return } }", lower)
two_loads = f"[{load}, {load}]"
one_load = f"[{load}]"
one_mma = f"[{mma}]"
for flag in (verify, lower):
    run(
        combined.replace(two_loads, one_load),
        flag,
        error="bundled DMA requires one completion per copy",
    )
    run(
        combined.replace(one_mma, f"[{mma}, {mma}]", 1),
        flag,
        error="a single bundled MMA requires one completion",
    )
    run(
        plain.replace(one_load, two_loads, 1),
        flag,
        error="inconsistent barrier arrival count",
    )
