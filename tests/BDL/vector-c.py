# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check single-panel K coverage, resident B and the rotating C/D addresses."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools")
)
import gemm
import inspect_plan
from bdl_stream import Program

OPT = Path(os.environ["BUDDY_OPT"])


def compile_plan(m, n, k, extra="", reject=False):
    result = subprocess.run(
        [
            OPT,
            "--aref-tile-gemm",
            "--kernel-contract-annotate",
            "--convert-contract-to-aref=pipeline=both order=nm reuse=true",
            f"--bdl-map=panel-pipeline=vector-c {extra}".rstrip(),
            "--bdl-plan-verify",
            "--bdl-emit",
            "--bdl-verify",
            "--bdl-print-plan",
        ],
        input=gemm.source(m, n, k, "nk", "separate"),
        text=True,
        capture_output=True,
    )
    assert result.returncode == int(reject), result.stderr[:500]
    if reject:
        assert "vector-c" in result.stderr, result.stderr[:500]
        return
    plan = json.loads(result.stderr)
    c = subprocess.check_output(
        [OPT.with_name("buddy-translate"), "--bdl-to-c"],
        input=result.stdout,
        text=True,
    )
    assert "#define BDL_PANEL_PIPELINE 1" in c
    assert "bdl_mload_c(" not in c
    assert (
        c.index("bdl_dma_a(") < c.index("bdl_config();") < c.index("bdl_wait(")
    )
    assert plan["panel_pipeline"] == "vector-c"
    assert plan["tk"] == 1 << (k - 1).bit_length()
    stream = Program(plan)
    slots = stream.slots
    # The previous tile in steady state uses inverse parity. The final
    # epilogue owns the current tile. Both refer to the same product.
    for even, odd in ((0, 1), (1, 0)):
        assert (
            f"bdl_v_add((parity ? {slots['D', even]} : {slots['D', odd]}), "
            f"{slots['P', 0]}, (parity ? {slots['C', even]} : "
            f"{slots['C', odd]}), 256);"
        ) in c
    tiles, tk = stream.total, plan["tk"]
    assert plan["stats"]["dma_bytes"] == (
        tiles * (32 * tk + 2 * 8192) + stream.nt * 64 * tk
    )
    assert plan["phases"]["repetitions"] == tiles
    counts = Counter()
    adds = Counter()
    for _, row, col, insn in stream:
        tile = stream.ordinal(row, col)
        op = insn["op"]
        counts[op] += 1
        if op.startswith("dma."):
            role = insn["role"]
            assert (
                insn["addr"] == slots[role, (col if role == "B" else tile) % 2]
            )
            assert insn["id"] == stream.dma_event(insn["desc"])
            assert role != "B" or row == 0
        elif op == "event.wait":
            assert insn["count"] == 1 + (insn["id"] == 0 and row == 0)
        elif op == "rvv.add":
            offset = insn["lhs"] - slots["P", 0]
            assert insn["rhs"] == slots["C", tile % 2] + offset
            assert insn["addr"] == slots["D", tile % 2] + offset
            adds[tile, offset] += 1
    assert adds == Counter(
        (t, chunk * 1024) for t in range(tiles) for chunk in range(8)
    )
    assert counts["rvm.load"] == tiles * 6 * (tk // 32)
    assert counts["rvm.mul"] == counts["rvm.store"] == tiles * 8
    assert counts["rvm.mma"] == tiles * 8 * (tk // 32 - 1)
    assert counts["event.wait"] == tiles * 5
    assert counts["dma.load"] == tiles * 2 + stream.nt
    assert counts["dma.store"] == tiles
    return plan


def check_viewer(plan):
    stream = Program(plan)
    lines = list(inspect_plan.summary(plan, 0, 0))
    assert any(f"output iterations={stream.total}" in line for line in lines)
    assert any("vector-c" in line and "E7 D ready" in line for line in lines)
    # At the first stripe boundary the outgoing tile has odd A, even B.
    # Both physical slots hold K0. Filtering K0 must retain all issues.
    for t in (0, stream.mt - 1, stream.mt, stream.total - 1):
        m, n = stream.coordinates(t)
        rows = list(inspect_plan.window(plan, m, n, 0, 1))
        expected = list(stream.iteration(t))
        assert len(rows) == len(expected)
        for seq, (row, (pc, i, j, insn)) in enumerate(zip(rows, expected)):
            assert (row.seq, row.pc, row.op) == (seq, pc, insn["op"])
            owner = stream.ordinal(i, j)
            if row.op in ("rvm.load", "rvm.mul", "rvm.mma"):
                assert row.panel == ("next/K0" if owner > t else "tile/K0")
            if row.op == "rvm.load":
                slot = (owner if insn["role"] == "A" else j) % 2
                assert row.args.startswith(f"{insn['role']}{slot} @")
            if row.op == "rvv.add":
                assert row.args.startswith(f"D{owner % 2} @")
                assert f" = P @0x{insn['lhs']:08x}" in row.args
                assert f" + C{owner % 2} @0x{insn['rhs']:08x}" in row.args
                assert row.panel == ("prev" if owner < t else "tile")
        assert any(r.phase == "prologue" for r in rows) == (t == 0)
        assert any(r.phase == "epilogue" for r in rows) == (
            t == stream.total - 1
        )
        assert "outside panel window" not in inspect_plan.report(
            lines, rows, True
        )


check_viewer(compile_plan(256, 256, 256))
for size in (64, 128):
    compile_plan(size, size, size)
compile_plan(32, 64, 64)
compile_plan(96, 128, 160)
compile_plan(96, 192, 67)
for shape in ((64, 64, 63), (96, 64, 257), (65, 128, 128), (64, 96, 64)):
    compile_plan(*shape, reject=True)
for option in ("tile-k=64", "event-consumer=rvm", "groups=2", "banks=compact"):
    compile_plan(96, 128, 128, option, reject=True)
