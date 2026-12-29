# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check the two K512 groups and the handoff across consecutive outputs."""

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
from bdl_stream import Program


def compile_plan(m, n, k=1024, layout="nk", initial="separate", reject=False):
    result = subprocess.run(
        [
            os.environ["BUDDY_OPT"],
            "--aref-tile-gemm",
            "--kernel-contract-annotate",
            "--convert-contract-to-aref=pipeline=both order=nm depth=2 reuse=true",
            "--aref-verify",
            "--bdl-map=panel-pipeline=overlap",
            "--bdl-plan-verify",
            "--bdl-print-plan",
        ],
        input=gemm.source(m, n, k, layout, initial),
        capture_output=True,
        text=True,
    )
    if reject:
        assert result.returncode == 1, result.stderr
        assert "panel-pipeline=overlap requires" in result.stderr, result.stderr
        return
    assert result.returncode == 0, result.stderr
    return json.loads(result.stderr)


def check(m, n):
    plan = compile_plan(m, n)
    tiles = m // 32 * (n // 64)
    assert plan["phases"]["repetitions"] == tiles
    stats, resources = plan["stats"], plan["resources"]
    assert stats["dma_bytes"] == m * 1024 * (n // 64) + n * 1024 + 8 * m * n
    assert stats["mma"] == 256 * tiles and stats["sync"] == 7 * tiles
    assert stats["spm_bytes"] == 120 * 1024
    assert resources["m_registers"] == resources["acc_registers"] == 8
    banks = {(s["role"], s["slot"]): s["bank"] for s in resources["spm"]}
    for role in "AB":
        assert [banks[role, k] for k in range(4)] == [1, 1, 0, 0]
    assert [banks[role, 0] for role in "PCD"] == [2, 2, 3]

    stream = Program(plan)
    issued, transfers = Counter(), Counter()
    for _, row, col, i in stream:
        tile = stream.ordinal(row, col)
        if i["op"] in ("rvm.mul", "rvm.mma"):
            issued[tile] += 1
        if i["op"] == "dma.load" and i["role"] == "B":
            assert row == 0
            transfers[col, i["panel"]] += 1
        if i["op"] == "event.wait":
            if i["id"] in (0, 1):
                assert i["count"] == (2 if row else 4)
            if i["id"] == 4:
                # The high half starts before the low slot is reclaimed.
                assert 128 < issued[tile] < 256
            if i["id"] == 3 and tile + 1 < tiles:
                assert issued[tile + 1] == plan["retire_at"]
        if i["op"] == "rvm.arrive" and i["id"] == 3 and tile + 1 < tiles:
            # The successor's K0 has already taken the released Accs.
            assert issued[tile + 1] == 8
    assert issued == dict.fromkeys(range(tiles), 256)
    assert transfers == {(j, k): 1 for j in range(n // 64) for k in range(4)}


check(32, 192)  # A new B stripe on every iteration.
check(96, 64)  # The final iteration still uses the resident B.
check(64, 128)  # Reuse and replacement in one launch.
for shape in ((32, 64), (33, 128), (64, 65), (64, 128, 768)):
    compile_plan(*shape, reject=True)
compile_plan(64, 128, layout="kn", reject=True)
compile_plan(64, 128, initial="inplace", reject=True)
compile_plan(64, 128, initial="zero", reject=True)
