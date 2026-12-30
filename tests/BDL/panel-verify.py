# RUN: %PYTHON %s 1024
# RUN: %PYTHON %s 512
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check hazards in a lowered multi-panel GEMM, including the stripe edge."""

import os
import re
import subprocess
import sys
from pathlib import Path

opt = os.environ["BUDDY_OPT"]
k = int(sys.argv[1])
source = Path(__file__).with_name("panel-pipeline.mlir").read_text()
ir = subprocess.check_output(
    [
        opt,
        "--aref-tile-gemm",
        "--kernel-contract-annotate",
        "--convert-contract-to-aref=pipeline=both order=nm depth=2 reuse=true",
        "--aref-verify",
        "--bdl-map=panel-pipeline=overlap",
        "--bdl-emit",
        "--bdl-verify",
    ],
    input=source.replace("x1024xi8", f"x{k}xi8"),
    text=True,
)


def lower(options):
    return subprocess.check_output(
        [
            opt,
            Path(__file__).with_name("panel-pipeline.mlir"),
            "--aref-tile-gemm",
            "--kernel-contract-annotate",
            "--convert-contract-to-aref=pipeline=both order=nm depth=2 reuse=true",
            "--aref-verify",
            "--bdl-map=panel-pipeline=overlap " + options,
            "--bdl-emit",
            "--bdl-verify",
        ],
        text=True,
    )


lines = ir.splitlines(keepends=True)


def reject(broken, *errors):
    result = subprocess.run(
        [opt, "--bdl-verify"],
        input="".join(broken),
        text=True,
        capture_output=True,
    )
    assert result.returncode == 1 and all(e in result.stderr for e in errors), (
        errors,
        result.stderr[:600],
    )


def edit(pattern, replacement, error):
    broken, count = re.subn(pattern, replacement, ir, count=1)
    assert count and broken != ir, pattern
    reject(broken, error)


def first(op):
    return next(i for i, line in enumerate(lines) if f"bdl.{op}" in line)


edit('panel_pipeline = "overlap"', 'panel_pipeline = "bad"', "unknown panel")
edit('event_consumer = "rvv"', 'event_consumer = "rvm"', "panel overlap")
edit("init = true", "init = false", "panel overlap")
edit("retire_at = 24", "retire_at = 12", "disagrees with retire_at")
# Even a tile-aligned shape must fit the DMA window before expanding guards.
edit(r"\bm = 64 :", f"m = {2**63 - 32} :", "packed DMA tensor exceeds DDR")
edit("delta = 1>", "delta = 3>", "invalid panel tile guard")
edit("bdl.rvv.arrive <id = 7>", "bdl.rvv.arrive <id = 8>", "event outside")
edit(
    f"id = 1, count = {k // 256}",
    "id = 1, count = 3",
    "incorrect event arrival",
)
edit("panel = 1,", f"panel = {k // 256},", "DMA panel outside packed tensor")
edit('role = "B", first = true', 'role = "B", first = false', "resident guard")
edit(r"bdl\.event\.ack <id = 0>", "", "incomplete event handshake")
edit("bdl.rvm.arrive <id = 4>", "", "incorrect event arrival")
edit("bdl.rvm.arrive <id = 3>", "bdl.rvv.arrive <id = 3>", "vector arrival")
edit("bdl.rvm.mul <", "bdl.rvm.mma <", "K coverage")
edit("bdl.rvm.mma <", "bdl.rvm.mul <", "K coverage")
edit(r"(bdl\.rvm\.mul <reg = )8", r"\g<1>9", "destination mismatch")
edit(r"(bdl\.rvm\.mul <.*lhs = )0", r"\g<1>-1", "matrix operand outside")
edit(r"(bdl\.rvm\.load <reg = )1,", r"\g<1>0,", "live matrix register")
edit(
    r"(bdl\.rvm\.load <reg = \d+, addr = )(\d+)",
    lambda match: match[1] + str(int(match[2]) + 256),
    "matrix load crosses a page",
)
edit(
    r"(bdl\.rvv\.add <.*count = )256",
    r"\g<1>192",
    "invalid vector add size",
)
edit(r"(bdl\.rvv\.add <.*rhs = )\d+", r"\g<1>0", "vector add row group")
edit(r"(bdl\.rvv\.add <.*), count = 256>", r"\1>", "missing required attribute")
edit(r"(    bdl\.rvv\.add .*\n)", r"\1\1", "duplicate vector add")
edit(r"    bdl\.rvv\.arrive <id = 7>\n", "", "incorrect event arrival")

# Issue the arrival too early, while keeping the wait in the right place.
# The last B load is safe on the first tile because B stays resident. On
# tile 1 the next A/B submission starts a new stripe and overwrites B.
low = first("event.bind <id = 4>")
for role, tile in (("A", 0), ("B", 1)):
    read = max(
        i
        for i, line in enumerate(lines[:low])
        if "bdl.rvm.load" in line and f'role = "{role}"' in line
    )
    broken = lines.copy()
    del broken[low : low + 2]
    broken[read:read] = lines[low : low + 2]
    reject(
        broken,
        f"panel tile {tile} ",
        "SPM overwrite before matrix readers completed",
    )

# Move the next A submits before confirming the high-half DMA. Overlapping
# generations of the same descriptor are illegal.
high_wait = first("event.wait <id = 1,")
low_wait = first("event.wait <id = 4,")
end = lines.index("    bdl.tile.end\n", low_wait) + 1
broken = lines.copy()
del broken[low_wait:end]
broken[high_wait:high_wait] = lines[low_wait:end]
reject(broken, "DMA descriptor reused across outstanding input groups")

# Delay the first Acc store until after its next overwriting multiply.
store, handoff = first("rvm.store <reg = 8,"), first("event.bind <id = 3>")
broken = lines.copy()
broken.insert(handoff, broken.pop(store))
reject(broken, "invalid Acc handoff")

# Remove all of the last K32 group, so no live operand reader exposes
# the omission. Only the last bit in each Acc's coverage is missing.
start = max(
    i
    for i, line in enumerate(lines[:store])
    if "bdl.event.unbind <id = 0>" in line
)
start = lines.index("    bdl.tile.end\n", start) + 1
reject(lines[:start] + lines[store:], "product store before K completion")

# An accepted v.arrive alone does not make the vector result available.
ready = first("event.wait <id = 7,")
broken = lines.copy()
del broken[ready : ready + 4]
reject(broken, "C/D DMA before vector completion")

# The matrix handoff does not prove C ready or D reusable by RVV. Remove
# each complete handshake (including the preceding-tile guard for D).
for event, tile in ((2, 2), (5, 1)):
    wait = first(f"event.wait <id = {event},")
    guard = int(event == 2)
    broken = lines[: wait - guard] + lines[wait + 4 + guard :]
    reject(broken, f"panel tile {tile} ", "vector add before product, C or D")

# Drop the complete final wait/clear/ack/unbind group.
last = max(
    i for i, line in enumerate(lines) if "bdl.event.wait <id = 2," in line
)
reject(lines[:last] + lines[last + 4 :], "missing final writeback")

# Two tiles. Publish E3(1) immediately after confirming E3(0), before
# vector processing of tile 0. Move the last low-half drain to the end:
# a complete RVM drain at return cannot prove that RVV read P(1) safely.
broken = lines.copy()
broken[1] = broken[1].replace("n = 128 :", "n = 64 :")
initial = lines[first("tile.begin <delta = 0>")]
final = lines[first("tile.begin <delta = 2>")]
close = lines[first("tile.end")]
broken[last + 4 : last + 4] = (
    lines[low : low + 2] + lines[low_wait : low_wait + 4]
)
for pos, size in ((handoff, 2), (low_wait, 4), (low, 2)):
    broken[pos : pos + size] = [initial, *lines[pos : pos + size], close]
after_e3 = lines.index(close, first("event.wait <id = 3,")) + 1
broken[after_e3:after_e3] = [final, *lines[handoff : handoff + 2], close]
reject(broken, "panel tile 1", "matrix arrival before all product stores")


# One DMA and one RVM arrival are required per E3 generation.
ir = lower("join-c-product")
lines = ir.splitlines(keepends=True)
assert ir.count("event.wait <id = 3, count = 2") == 2
assert "event.bind <id = 5>" not in ir
edit("id = 3, count = 2", "id = 3, count = 1", "incorrect event arrival")
edit(r"bdl\.dma\.load <id = 3, .*", "", "invalid matrix arrival")
edit(r"bdl\.rvm\.arrive <id = 3>", "", "incorrect event arrival")
edit("id = 3, desc = 2", "id = 5, desc = 2", "DMA must produce")
edit("event.bind <id = 3>", "event.bind <id = 5>", "event outside")
edit('panel_pipeline = "overlap"', 'panel_pipeline = "off"', "join-c-product")
for op, reason in (
    ("dma.load <id = 3,", "duplicate or misplaced"),
    ("rvm.arrive <id = 3>", "invalid matrix arrival"),
    ("event.bind <id = 3>", "event rebound"),
):
    pos = first(op)
    reject(lines[: pos + 1] + lines[pos:], reason)

marker = first("rvm.arrive <id = 3>")
last_store = max(i for i, line in enumerate(lines) if "bdl.rvm.store" in line)
broken = lines.copy()
broken.insert(last_store, broken.pop(marker))
reject(broken, "matrix arrival before all product stores")

# With both optimizations enabled, each Event is at the first legal
# position. Moving it before the load/store must still be rejected.
ir = subprocess.check_output(
    [
        opt,
        Path(__file__).with_name("panel-pipeline.mlir"),
        "--aref-tile-gemm",
        "--kernel-contract-annotate",
        "--convert-contract-to-aref=pipeline=both order=nm depth=2 reuse=true",
        "--aref-verify",
        "--bdl-map=panel-pipeline=overlap early-event-arrive=true reuse-b-registers=true",
        "--bdl-emit",
        "--bdl-verify",
    ],
    text=True,
)
lines = ir.splitlines(keepends=True)
for eid, reason in (
    (4, "SPM overwrite before matrix readers completed"),
    (3, "matrix arrival before all product stores"),
):
    i = first(f"event.bind <id = {eid}>")
    broken = lines.copy()
    broken[i - 1 : i + 2] = lines[i : i + 2] + lines[i - 1 : i]
    reject(broken, reason)

# Suppressing a stripe head load would carry B into the wrong N stripe.
i = max(
    n
    for n, line in enumerate(lines)
    if "rvm.load" in line and 'role = "B"' in line
)
reject(
    lines[: i - 1] + lines[i + 2 :],
    "matrix operand, K step or destination mismatch",
)
