# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Keep split structured loader/storer pipelines stable under the legacy pass."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools")
)
import aref_replay
import gemm

sw = "--aref-sw-pipeline"
combine = "--aref-combine"
verify = "--aref-verify"
stage = "--aref-assign-stage-phase"
functional = "--aref-simulate=check-functional=true"


def run(ir, *args):
    result = subprocess.run(
        [os.environ["BUDDY_OPT"], *args],
        input=ir,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return result


def convert(m, n, k, layout, initial, relu, order, pipeline, depth=2):
    return run(
        gemm.source(m, n, k, layout, initial, relu),
        "--aref-tile-gemm=panel-k=32",
        "--kernel-contract-annotate",
        "--convert-contract-to-aref=tile-m=16 tile-n=16 panel-k=32 "
        f"order={order} pipeline={pipeline} window=2 depth={depth}",
    ).stdout


def check(layout, initial, relu, order, pipeline, depth=2):
    m, n = (49, 34) if order == "nm" else (34, 49)
    # Request more than 2048 contractions, then shorten only the K trip
    # count and adjust its tail offset to bound Python replay's closure size.
    large = convert(m, n, 8209, layout, initial, relu, order, pipeline, depth)
    plain = (
        large.replace("8209", "113")
        .replace("8192", "96")
        .replace("constant 256 : index", "constant 3 : index")
    )
    plain = run(plain, verify).stdout
    after = run(plain, sw, verify).stdout
    assert plain == after and run(after, sw).stdout == after
    assert plain.count("aref.with @storer") == 1
    loader, rest = plain.split("aref.with @loader", 1)[1].split(
        "aref.with @storer"
    )
    storer, _ = rest.split("aref.with @rvm")
    assert "<dma_store>" not in loader
    assert "<dma_load>" not in storer
    assert "aref.wait_store" not in plain
    plan = {
        "m": m,
        "n": n,
        "k": 113,
        "nk": layout != "kn",
        "init": initial != "zero",
        "relu": relu,
    }
    data = gemm.inputs(plan, 42)
    expected = gemm.reference(plan, *data)
    reports = []
    for flags in ((), (sw,), (sw, combine)):
        result = run(plain, *flags, functional, "--aref-print-schedule")
        report = json.loads(result.stderr)
        checked = aref_replay.validate(report, plan, data, expected)
        assert checked["matched"] == m * n
        reports.append(report)
        loads = [
            t
            for t in sorted(report["tasks"], key=lambda t: t["sequence"])
            if t["kind"] in ("load_c", "load_a", "load_b")
        ]
        seed = ["load_c"] if plan["init"] else []
        prefix = seed + ["load_a", "load_b"] * 4
        assert [t["kind"] for t in loads[: len(prefix)]] == prefix
        copy_tasks = [t for t in report["tasks"] if t["resource"] == "copy"]
        assert all(t["engine"] == "loader" for t in loads)
        assert all(
            t["engine"] == "storer" for t in copy_tasks if t["kind"] == "store"
        )
    before, pipelined = [r["metrics"] for r in reports[:2]]
    assert pipelined["task_count"] == before["task_count"]
    assert pipelined["makespan"] == before["makespan"]
    lowered = run(
        after, combine, stage, verify, functional, "--aref-lower", verify
    ).stdout
    assert "!aref.token" not in lowered
    assert "aref.wait_store" not in lowered
    assert "aref.arrive_store_barrier" not in lowered
    assert "aref.wait_barrier" in lowered
    assert "aref.arrive_barrier" in lowered
    run(
        after,
        combine,
        "--bdl-map",
        "--bdl-plan-verify",
        "--bdl-emit",
        "--bdl-verify",
    )
    return plain


def mark_loops(ir):
    """Attach loop metadata to every loop without relying on SSA names."""
    ends = []
    for match in re.finditer(r"scf\.for[^\n]+\{", ir):
        depth = 1
        pos = match.end()
        while depth:
            depth += (ir[pos] == "{") - (ir[pos] == "}")
            pos += 1
        ends.append(pos)
    for pos in sorted(ends, reverse=True):
        ir = ir[:pos] + " {test.pipeline_hint = 7 : i64}" + ir[pos:]
    return run(ir, verify).stdout


plain = check("kn", "inplace", True, "nm", "both")
check("nk", "zero", False, "mn", "both")
check("strided", "separate", True, "nm", "inter")
check("nk", "inplace", False, "mn", "both", depth=1)
check("kn", "inplace", True, "nm", "intra")
check("kn", "zero", False, "mn", "serial")

# Check the actual large shape, including the two-tile (one steady step)
# boundary and the full, tail-free K loop.
long_k = convert(16, 32, 32800, "kn", "inplace", False, "mn", "both")
assert run(long_k, sw, functional).stdout == long_k

# Zero-K structured output still has a storer, including when no DMA loader
# exists. Shorten the output loop after selecting the structured path.
for initial, relu in (("zero", False), ("zero", True), ("separate", True)):
    for pipeline in ("both", "intra"):
        large = convert(16, 32800, 0, "kn", initial, relu, "mn", pipeline)
        small = large.replace("32800", "48").replace(
            "constant 2050 : index", "constant 3 : index"
        )
        result = run(small, verify, functional, "--aref-print-schedule")
        plan = {
            "m": 16,
            "n": 48,
            "k": 0,
            "nk": False,
            "init": initial != "zero",
            "relu": relu,
        }
        data = gemm.inputs(plan, 42)
        checked = aref_replay.validate(
            json.loads(result.stderr), plan, data, gemm.reference(plan, *data)
        )
        assert checked["matched"] == 16 * 48
        assert (initial != "zero") == ("aref.with @loader" in small)
        assert "aref.with @storer" in small
        run(small, sw, combine, stage, verify, "--aref-lower", verify)

# Preserve existing schedules, explicit stage operands and disallowed
# cross-output overlap. Skip unproven in-place disjointness.
for ir in (
    convert(16, 32, 96, "kn", "inplace", True, "mn", "both"),
    run(plain, stage).stdout,
    run(plain, combine).stdout,
    plain.replace("aref.window = 2", "aref.window = 1"),
    plain.replace('aref.pipeline = "both"', 'aref.pipeline = "intra"'),
    plain.replace('aref.pipeline = "both"', 'aref.pipeline = "serial"'),
    mark_loops(plain),
    run(plain.replace("scf.for ", "scf.for unsigned "), verify).stdout,
    re.sub(r"arith.muli (%\w+), (%\w+)", r"arith.muli \2, \1", plain),
):
    assert run(ir, sw).stdout == ir

# An invalid input protocol must not be hidden by the transformation.
bad = subprocess.run(
    [os.environ["BUDDY_OPT"], sw],
    input=plain.replace("<dma_store>", "<dma_load>", 1),
    capture_output=True,
    text=True,
)
assert bad.returncode == 1
assert "#aref.async_op<dma_load> requires put.exit" in bad.stderr, bad.stderr
