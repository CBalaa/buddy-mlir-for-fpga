# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Reject premature slot reuse and missing completions in vector-c."""

import os
import re
import subprocess
from pathlib import Path

opt = os.environ["BUDDY_OPT"]


def check(ir):
    lines = ir.splitlines(keepends=True)

    def first(op, start=0):
        return next(
            j for j in range(start, len(lines)) if f"bdl.{op}" in lines[j]
        )

    def reject(broken, *reasons):
        result = subprocess.run(
            [opt, "--bdl-verify"],
            input="".join(broken),
            text=True,
            capture_output=True,
        )
        assert result.returncode == 1 and all(
            reason in result.stderr for reason in reasons
        ), (reasons, result.stderr[:600])

    def edit(pattern, replacement, reason):
        broken, count = re.subn(pattern, replacement, ir, count=1)
        assert count and broken != ir
        reject(broken, reason)

    edit("    bdl.rvm.config\n", "", "missing initial RVM configuration")
    edit("retire_at = 16", "retire_at = 8", "vector-c requires")
    for event in (1, 4):
        edit(
            "event.bind <id = 5>", f"event.bind <id = {event}>", "event outside"
        )
    edit("id = 0, count = 2", "id = 0, count = 1", "incorrect event arrival")
    edit("bdl.rvm.mul <", "bdl.rvm.mma <", "K coverage")
    edit(r"(bdl\.rvm\.store <.*addr = )\d+", r"\g<1>0", "wrong address")
    edit(r"(bdl\.rvv\.add <.*rhs = )\d+", r"\g<1>0", "vector add row group")
    edit(r"(    bdl\.rvv\.add .*\n)", r"\1\1", "duplicate vector add")
    edit("    bdl.rvv.arrive <id = 7>\n", "", "incorrect event arrival")

    # Keep the lowered issue list intact but give it just one output tile.
    # The previous tile never exists, yet its HAL calls must compile.
    single = re.sub(r"\bm = \d+ : i64", "m = 32 : i64", ir, count=1)
    single = re.sub(r"\bn = \d+ : i64", "n = 64 : i64", single, count=1)
    subprocess.run(
        [opt, "--bdl-verify", "-o", os.devnull],
        input=single,
        text=True,
        check=True,
    )
    add = first("rvv.add")
    assert "bdl.tile.begin <delta = -1>" in lines[add - 1]
    for field, value, reason in (
        ("count", 128, "invalid vector add size"),
        ("addr", 0, "invalid vector add size or destination"),
        ("lhs", 0, "wrong vector add row group"),
        ("rhs", 0, "wrong vector add row group"),
    ):
        broken = single.splitlines(keepends=True)
        broken[add] = re.sub(
            rf"{field} = \d+", f"{field} = {value}", broken[add]
        )
        reject(broken, reason)

    # Move the next AB submit before E3. At t=1, A(2) reuses A(0)'s
    # physical slot while the last reader of A(0) is still outstanding.
    release = first("event.wait <id = 3,") - 1
    start = first("event.bind <id = 0>", release) - 1
    end = first("tile.end", start) + 1
    assert release < start
    broken = lines.copy()
    del broken[start:end]
    broken[release:release] = lines[start:end]
    reject(broken, "panel tile 1 ", "SPM overwrite before matrix readers")

    # Omitting the guarded B submit only fails at the next stripe head.
    b = first("dma.load <id = 0, desc = 1,", start)
    reject(
        lines[:b] + lines[b + 1 :], "panel tile 1 ", "incorrect event arrival"
    )

    # Moving the C DMA one tile earlier would wrap C(2) onto C(0) before
    # the final vector read. Acknowledging E5 does not release that slot.
    seed = first("event.bind <id = 5>")
    ready = first("event.wait <id = 5,")
    preload = lines[seed : seed + 2] + lines[ready : ready + 4]
    broken = lines.copy()
    del broken[ready : ready + 4]
    broken[seed : seed + 2] = [
        lines[first("tile.begin <delta = 0>")],
        *preload,
        lines[first("tile.end")],
        lines[first("tile.begin <delta = 1>")],
        *preload,
        lines[first("tile.end")],
    ]
    reject(broken, "panel tile 1 ", "C/D DMA before vector completion")

    # E7 protects the shared product buffer as well as the DMA source.
    added = first("event.wait <id = 7,")
    reject(
        lines[:added] + lines[added + 4 :], "C/D DMA before vector completion"
    )
    final = first("event.wait <id = 2,", first("tile.begin <delta = 2>"))
    reject(lines[:final] + lines[final + 4 :], "missing final writeback")


if __name__ == "__main__":
    source = Path(__file__).with_name("panel-pipeline.mlir").read_text()
    check(
        subprocess.check_output(
            [
                opt,
                "--aref-tile-gemm",
                "--kernel-contract-annotate",
                "--convert-contract-to-aref=pipeline=both order=nm depth=2 reuse=true",
                "--bdl-map=panel-pipeline=vector-c",
                "--bdl-emit",
                "--bdl-verify",
            ],
            input=source.replace("x1024xi8", "x128xi8"),
            text=True,
        )
    )
