# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check independent E2, prefetch, writeback and E3 points across tiles."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools")
)
import gemm
from bdl_stream import Program
from inspect_plan import summary, window
from simulator import Machine

BASE = "event-consumer=rvv defer-drain=true"


def run(source, *passes, reject=False):
    result = subprocess.run(
        [os.environ["BUDDY_OPT"], *passes],
        input=source,
        capture_output=True,
        text=True,
    )
    assert result.returncode == int(reject), (passes, result.stderr)
    return result


def scheduled(m=65, n=33, k=235, order="nm"):
    return run(
        gemm.source(m, n, k, "nk", "separate"),
        "--aref-tile-gemm",
        "--kernel-contract-annotate",
        "--convert-contract-to-aref",
        "--aref-optimize",
        f"--aref-schedule=pipeline=both order={order}",
        "--aref-schedule-verify",
    ).stdout


def emit(ir, options, resident=False):
    mapped = run(
        ir,
        f"--bdl-map={BASE} resident={str(resident).lower()} {options}",
        "--bdl-plan-verify",
        "--bdl-print-plan",
    )
    plan = json.loads(mapped.stderr)
    bdl = run(mapped.stdout, "--bdl-emit", "--bdl-verify").stdout
    reread = run(bdl, "--bdl-verify", "--bdl-print-plan")
    assert json.loads(reread.stderr) == plan
    assert plan["resident"] == resident
    data = gemm.inputs(plan, 37)
    expected = gemm.reference(plan, *data)
    for limit in (0, 1, 3):
        result, _ = Machine(plan, *data, queue_limit=limit).run()
        np.testing.assert_array_equal(result, expected)
    return bdl, plan


def check(plan, points, stages=2, groups=1, merged=False, interleave=False):
    # All cases use 32x32x256, including partial edge tiles.
    drain, prefetch, write, wait = points
    keys = ("drain_at", "prefetch_at", "writeback_at", "writeback_wait_at")
    assert tuple(plan[k] for k in keys) == points
    assert plan["input_stages"] == stages and plan["acc_groups"] == groups
    assert plan["interleave_cd"] == interleave
    assert plan["input_events"] == ("merged" if merged else "split")
    stream = Program(plan)
    total = stream.total
    resources = plan["resources"]
    assert resources["acc_registers"] == 4 * groups
    slots = {(s["role"], s["slot"]): s for s in resources["spm"]}
    assert len(slots) == 3 * stages + 2
    assert plan["stats"]["spm_bytes"] == stages * (2 * 8192 + 4096) + 8192
    assert plan["stats"]["mma"] == 32 * total
    assert plan["stats"]["sync"] == (3 if merged else 4) * total
    if stages == 3:
        for role in "AB":
            assert [slots[role, s]["bank"] for s in range(3)] == [1, 2, 0]
        assert slots["A", 2]["addr"] >= slots["C", 2]["addr"] + 4096

    # Each dynamic transfer is keyed by its target tile, even in the
    # epilogue where the two E3 handshakes have different owners.
    for t in range(total):
        mma = 0
        waits, stores, seeds, transfers, cd = [], [], [], [], []
        for _, m, n, i in stream.iteration(t):
            owner = stream.ordinal(m, n)
            op, role = i["op"], i["role"]
            if op == "rvm.mma":
                assert owner == t
                assert i["reg"] == 8 + (t % groups) * 4 + mma % 4
                mma += 1
            if op in ("dma.load", "dma.store"):
                generation = owner
                if plan["resident"] and role == stream.stationary:
                    generation = n if stream.nm else m
                slot = generation % (2 if role == "D" else stages)
                assert i["addr"] == slots[role, slot]["addr"]
                if op == "dma.load":
                    assert i["id"] == int(role == "C" and not merged)
                    transfers.append((owner, mma, role))
                else:
                    stores.append((owner, mma))
            if op == "event.wait":
                waits.append((owner, mma, i["id"], i["count"]))
            if op in ("rvm.store", "rvm.load") and role in "CD":
                cd.append((role, owner, i["reg"]))
            if op == "event.bind" and i["id"] in (0, 1):
                seeds.append((owner, i["id"]))
        assert mma == 32
        last = t == total - 1
        targets = ([(0, 0)] if not t else []) + (
            [] if last else [(t + 1, prefetch)]
        )
        stationary = stream.stationary if plan["resident"] else None
        inner = stream.mt if stream.nm else stream.nt
        assert sorted(transfers) == sorted(
            (owner, at, role)
            for owner, at in targets
            for role in "ABC"
            if role != stationary or owner % inner == 0
        )
        assert sorted(seeds) == [
            (owner, eid)
            for owner, _ in targets
            for eid in ([0] if merged else [0, 1])
        ]
        count = (3 if merged else 2) - int(bool(stationary and t % inner))
        expected = [(t, 0, 0, count)]
        if not merged:
            expected.append((t, 0, 1, 1))
        if t:
            expected.append((t - 1, drain, 2, 1))
        if t >= 2:
            expected.append((t - 2, wait, 3, 1))
        if last:
            expected.extend([(t - 1, 32, 3, 1), (t, 32, 2, 1), (t, 32, 3, 1)])
            assert waits[-3:] == expected[-3:]
        assert sorted(waits) == sorted(expected)
        assert stores == ([(t - 1, write)] if t else []) + (
            [(t, 32)] if last else []
        )
        expected = []
        for r in range(4):
            if t and interleave:
                expected.append(("D", t - 1, 8 + ((t - 1) % groups) * 4 + r))
            expected.append(("C", t, 8 + (t % groups) * 4 + r))
        if last or not interleave:
            expected.extend(
                ("D", t, 8 + (t % groups) * 4 + r) for r in range(4)
            )
        assert cd == expected


ir = scheduled()
split, plan = emit(ir, "drain-at=5 writeback-wait-at=5")
check(plan, (5, 5, 5, 5))
_, plan = emit(
    ir, "drain-at=4 prefetch-at=32 writeback-at=17 writeback-wait-at=8"
)
check(plan, (4, 32, 17, 8))

# t+1 may precede E2(t-1) with three input generations. Output DMA
# descriptors still require E3(t-2), and the source still requires E2.
early = "input-stages=3 prefetch-at=1 drain-at=7 writeback-at=32 writeback-wait-at=13"
merged, plan = emit(
    ir, early + " input-events=merged acc-groups=2 interleave-cd=true"
)
check(plan, (7, 1, 32, 13), 3, 2, True, True)
assert "shared bank 0" in "\n".join(summary(plan, 2, 0))
middle = list(window(plan, 2, 0, 0, 1))
assert all(row.phase == "tile" for row in middle)
assert any(row.panel == "prev2" and row.op == "event.wait" for row in middle)
assert any(row.panel == "prev" and "Acc12" in row.args for row in middle)
tail = list(window(plan, 2, 1, 0, 1))
assert [
    row.panel
    for row in tail
    if row.phase == "epilogue" and row.op == "event.wait"
] == ["prev", "out", "out"]
_, plan = emit(
    scheduled(97, 65, order="mn"), early + " input-events=merged", True
)
check(plan, (7, 1, 32, 13), 3, merged=True)
# Exactly two tiles never run guard -2. E3(0) must survive until the tail.
two, plan = emit(scheduled(32, 33), "acc-groups=2 interleave-cd=true")
check(plan, (1, 1, 1, 1), groups=2, interleave=True)


def reject_edit(bdl, pattern, replacement):
    broken, n = re.subn(pattern, replacement, bdl, count=1)
    assert n == 1 and broken != bdl, pattern
    # Verify the mutation parses before testing resource/lifetime rejection.
    run(broken)
    run(broken, "--bdl-verify", reject=True)


# Swap whole guards with identical issue points. Metadata and MMA counts
# remain valid, but prefetch now overwrites live A/B/C before E2 unbind.
guard = r"    bdl\.tile\.begin <delta = {}>\n(?:    .*\n)*?    bdl\.tile\.end\n"
reject_edit(split, f"({guard.format(-1)})({guard.format(1)})", r"\2\1")
# Moving E3 after writeback rebinds the live descriptor. Dropping the
# final acknowledgement leaves the output DMA unobserved at return.
reject_edit(
    split,
    f"({guard.format(-2)})({guard.format(-1)}{guard.format(1)}{guard.format(-1)})",
    r"\2\1",
)
reject_edit(
    split, r"    bdl.event.unbind <id = 3>\n(?=    bdl.tile.end\n  })", ""
)
reject_edit(merged, r"(bdl.event.wait <id = 0, count = )3", r"\g<1>2")
reject_edit(merged, r"(bdl.rvm.store <reg = )8", r"\g<1>9")
reject_edit(merged, r"(bdl.rvm.mma <reg = )8", r"\g<1>12")
reject_edit(merged, "acc_groups = 2", "acc_groups = 1")
reject_edit(merged, "input_stages = 3", "input_stages = 2")
reject_edit(merged, "prefetch_at = 1 ", "prefetch_at = 2 ")

for options in (
    "drain-at=0",
    "prefetch-at=33",
    "writeback-wait-at=0",
    "drain-at=7 prefetch-at=1",
    "drain-at=7 writeback-at=6",
    "writeback-wait-at=3 writeback-at=2",
    "input-stages=4",
    "input-stages=3 banks=compact",
    "input-events=invalid",
    "acc-groups=1 interleave-cd=true",
    "acc-groups=2 groups=1 tile-m=64",
    "drain-at=1 wait-placement=edges",
):
    run(ir, f"--bdl-map={BASE} {options}", reject=True)
for bad in (scheduled(32, 32), scheduled(k=257)):
    run(bad, f"--bdl-map={BASE} input-stages=3", reject=True)

# Even on a two-tile grid the skipped t-2 path must encode a legal E3 wait.
reject_edit(two, r"(bdl.event.wait <id = 3, count = )1", r"\g<1>-2")
reject_edit(two, r"    bdl.event.clear <id = 3>\n", "")
reject_edit(
    two, r"(    bdl.tile.begin <delta = 2>\n)", r"\1    bdl.tile.end\n\1"
)
reject_edit(
    merged,
    r"(    bdl.tile.begin <delta = 2>\n(?:    bdl.event.*\n){4})",
    r"\1    bdl.tile.end\n    bdl.tile.begin <delta = 2>\n",
)
