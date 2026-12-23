# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Verify wide GEMM operand lifetimes and cross-tile Acc handoff."""

import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools")
)
import gemm
from bdl_stream import Program
from physical_stream import expand
from simulator import Machine

OPT = Path(os.environ["BUDDY_OPT"])
EXAMPLE = Path(gemm.__file__).resolve().parents[1]
OPTIONS = {
    "event_consumer": "rvv",
    "defer_drain": "true",
    "resident": "true",
    "tile_n": 64,
    "groups": 1,
    "input_events": "merged",
    "input_stages": 3,
    "drain_at": 24,
    "writeback_at": 24,
    "prefetch_at": 4,
    "writeback_wait_at": 4,
    "last_use": "true",
    "banks": "colored",
    "acc_handoff": 2,
}


def run(source, *passes, tool=OPT, reject=False):
    result = subprocess.run(
        [tool, *passes], text=True, input=source, capture_output=True
    )
    assert result.returncode == int(reject), (passes, result.stderr)
    return result


def schedule(m, n, k, order="nm", initial="separate"):
    return run(
        gemm.source(m, n, k, "nk", initial),
        "--aref-tile-gemm",
        "--kernel-contract-annotate",
        "--convert-contract-to-aref",
        "--aref-optimize",
        f"--aref-schedule=pipeline=both order={order}",
        "--aref-schedule-verify",
    ).stdout


def mapper(direct=False, **overrides):
    prefix = "--bdl-plan=pipeline=both " if direct else "--bdl-map="
    return prefix + " ".join(
        f"{key.replace('_', '-')}={str(value).lower()}"
        for key, value in (OPTIONS | overrides).items()
    )


def emit(ir, **overrides):
    mapped = run(
        ir, mapper(**overrides), "--bdl-plan-verify", "--bdl-print-plan"
    )
    plan = json.loads(mapped.stderr)
    bdl = run(mapped.stdout, "--bdl-emit", "--bdl-verify").stdout
    assert plan == json.loads(run(bdl, "--bdl-print-plan").stderr)
    run(bdl, "--bdl-to-c", tool=OPT.with_name("buddy-translate"))
    data = gemm.inputs(plan, 17)
    reference = gemm.reference(plan, *data)
    for limit in (0, 1, 3):
        actual, _ = Machine(plan, *data, queue_limit=limit).run()
        np.testing.assert_array_equal(actual, reference)
    return bdl, plan


def check(plan, handoff):
    assert plan["last_use"] and plan.get("acc_handoff", 0) == handoff
    assert plan["resources"]["m_registers"] == 6
    assert plan["resources"]["acc_registers"] == 8
    stream = Program(plan)
    steps = plan["tk"] // 32
    slots = {(s["role"], s["slot"]): s for s in plan["resources"]["spm"]}
    if plan["banks"] == "colored":
        for role, banks in (
            ("A", [0, 1, 2]),
            ("B", [0, 2, 1]),
            ("C", [0, 1, 2]),
            ("D", [3, 3]),
        ):
            assert [slots[role, s]["bank"] for s in range(len(banks))] == banks

    # Count MMAs by logical owner, including the ones issued by t+1.
    # A0 has four readers, A1 four more, B0..3 have two readers each.
    # Their respective last uses in a row-major K32 step are 4,8,5,6,7,8.
    count, transfers, arrivals = Counter(), Counter(), []
    reloads = [4, 8, 5, 6, 7, 8]
    prefix = []
    for _, m, n, i in stream:
        t = stream.ordinal(m, n)
        op, role, reg = i["op"], i["role"], i["reg"]
        if op == "rvm.mma":
            assert reg == 8 + count[t] % 8
            count[t] += 1
        if op == "rvm.arrive":
            assert count[t] == steps * 8
            arrivals.append((t, count[t + 1]))
        if op == "event.wait" and i["id"] == 2 and t + 1 < stream.total:
            assert count[t + 1] == plan["drain_at"]
        if op == "event.wait" and i["id"] == 3 and t + 2 < stream.total:
            assert count[t + 2] == plan["writeback_wait_at"]
        if op == "dma.load" and t:
            assert count[t - 1] == plan["prefetch_at"]
        if op == "dma.store" and t + 1 < stream.total:
            assert count[t + 1] == plan["writeback_at"]
        if op.startswith("dma.") or op in ("rvm.load", "rvm.store"):
            phase = t
            if plan["resident"] and role == stream.stationary:
                phase = n if stream.nm else m
            slot = phase % (2 if role == "D" else 3)
            if plan.get("pin_first_a") and role == "A" and m == 0:
                slot = 3
                if op == "dma.load":
                    assert n == 0
            base = slots[role, slot]["addr"]
            if op.startswith("dma."):
                assert i["addr"] == base
                transfers[role] += 1
            elif role in ("A", "B"):
                offset = (
                    i["addr"]
                    - base
                    - (reg if role == "A" else reg - 2) * 16 * plan["tk"]
                )
                assert offset in range(0, plan["tk"], 32)
                step = offset // 32
                assert count[t] == (
                    8 * (step - 1) + reloads[reg] if step else 0
                )
            else:
                row, col = divmod(reg - 8, 4)
                assert i["addr"] == base + 4096 * row + 64 * col
        if handoff and count[0] > (steps - 1) * 8 and count[1] <= handoff:
            if op in ("rvm.mma", "rvm.load", "rvm.store", "rvm.arrive"):
                prefix.append((op, t, reg))
    assert count == dict.fromkeys(range(stream.total), 8 * steps)
    assert arrivals == [
        (t, handoff if t + 1 < stream.total else 0) for t in range(stream.total)
    ]
    if handoff:
        # The old K tail releases each Acc before the new C can occupy it.
        expected = []
        for reg in range(8, 16):
            expected.extend([("rvm.mma", 0, reg), ("rvm.store", 0, reg)])
            if reg < 8 + handoff:
                expected.append(("rvm.load", 1, reg))
        expected.extend(("rvm.load", 1, r) for r in range(6))
        expected.extend(("rvm.mma", 1, 8 + r) for r in range(handoff))
        expected.append(("rvm.arrive", 0, 0))
        expected.extend(("rvm.load", 1, r) for r in range(8 + handoff, 16))
        assert prefix == expected
    return transfers


def host_cd(bdl):
    # Check the actual descriptor selection, even if staging both cases
    # would pass the scalar reference. selftest.c reserves raw C/D before
    # staged A/B and the two aligned fallback buffers after staged A/B.
    harness = """
#define main host_main
#include "host_device.c"
#undef main
static void check_cd(void) {
  for (int i = 2; i <= 3; ++i) {
    assert(heights[i] == BDL_M && widths[i] == BDL_N);
    assert(BDL_CD_SKEW ? buffers[i] > buffers[1] : buffers[i] < buffers[0]);
  }
}
int main(void) {
  if (atexit(check_cd)) return 1;
  boot_main();
}
"""
    code = run(bdl, "--bdl-to-c", tool=OPT.with_name("buddy-translate")).stdout
    assert "#define BDL_DIRECT_CD 1" in code
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "kernel.c").write_text(code)
        exe = Path(tmp) / "host"
        for skew in (0, 4):
            subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-O2",
                    f"-DBDL_CD_SKEW={skew}",
                    "-I",
                    tmp,
                    "-I",
                    EXAMPLE / "tools",
                    "-I",
                    EXAMPLE / "runtime",
                    "-x",
                    "c",
                    "-",
                    "-o",
                    exe,
                ],
                text=True,
                input=harness,
                check=True,
            )
            assert subprocess.check_output([exe], text=True).strip() == (
                "BDL PASS matched=65536 guards=pass cycles=0x0"
            )


ir = schedule(256, 256, 256)
joined, plan = emit(ir)
assert plan["banks"] == "colored"
assert check(plan, 2) == {"A": 32, "B": 4, "C": 32, "D": 32}
assert plan["stats"]["mma"] == 2048 and plan["stats"]["sync"] == 96
assert plan["stats"]["spm_bytes"] == 112 * 1024
assert plan["stats"]["dma_bytes"] == 832 * 1024

# Pin A[0] across all four N stripes. E0 loses one arrival at every
# stripe boundary after the prologue, and B is resident inside a stripe.
pinned, plan = emit(ir, pin_first_a=True, direct_cd=True)
assert plan["pin_first_a"] and plan["direct_cd"]
assert check(plan, 2) == {"A": 29, "B": 4, "C": 32, "D": 32}
assert plan["stats"]["spm_bytes"] == 120 * 1024
assert plan["stats"]["dma_bytes"] == 808 * 1024
assert plan["stats"]["mma"] == 2048 and plan["stats"]["sync"] == 96
assert [
    i["count"]
    for _, _, _, i in Program(plan)
    if i["op"] == "event.wait" and i["id"] == 0
] == [3] + [2] * 31
cd = [
    i
    for i in expand(plan)
    if i["op"] in ("dma.load", "dma.store") and i["role"] in ("C", "D")
]
assert len(cd) == 64
for i in cd:
    assert (i["row"], i["col"]) == (32 * i["m"], 64 * i["n"])
    assert i["ddr_stride"] == 1024 and i["stride"] == 256
host_cd(pinned)

# Pinning also works with partial M/N tiles. Direct C/D independently
# accepts full output tiles even if the reduction panel needs padding.
partial = schedule(33, 65, 223)
_, plan = emit(partial, pin_first_a=True)
assert check(plan, 2) == {"A": 3, "B": 2, "C": 4, "D": 4}
_, plan = emit(schedule(64, 64, 223), direct_cd=True)
assert plan["direct_cd"] and not plan.get("pin_first_a")
assert check(plan, 2) == {"A": 2, "B": 1, "C": 2, "D": 2}

# Separate last-use placement from coloring and Acc handoff. Also stress
# a two-tile epilogue with two K32 steps and a partial M/N/K tile.
slide, plan = emit(
    schedule(65, 131, 223), direct=True, banks="split", acc_handoff=0
)
check(plan, 0)
short = schedule(17, 65, 33, "mn")
_, plan = emit(short, tile_k=64, acc_handoff=1, drain_at=8, writeback_at=8)
check(plan, 1)
# A single row releases B0 after the first MMA. The reload can precede
# E2 and the remaining C seeds without changing their K order.
_, plan = emit(
    short,
    tile_m=16,
    tile_k=64,
    resident="false",
    drain_at=4,
    writeback_at=4,
    acc_handoff=3,
)
first = [i for _, _, _, i in Program(plan).iteration(0)]
mma = next(pc for pc, i in enumerate(first) if i["op"] == "rvm.mma")
assert first[mma + 1]["op"] == "rvm.load"
assert first[mma + 1]["reg"] == first[mma]["rhs"]


def reject_edit(source, pattern, replacement):
    broken, n = re.subn(pattern, replacement, source, count=1)
    assert n == 1 and broken != source, pattern
    run(broken)
    run(broken, "--bdl-verify", reject=True)


# Both A and B still have a reader if their next load moves one MMA up.
for acc, operand in ((11, 0), (12, 2)):
    reject_edit(
        slide,
        rf"(    bdl.rvm.mma <reg = {acc},.*\n)(    bdl.rvm.load <reg = {operand},.*\n)",
        r"\2\1",
    )
# Preserve the guard and instruction count but seed the next Acc too soon.
reject_edit(
    joined,
    r"(    bdl.tile.begin <delta = -1>\n    bdl.rvm.mma .*\n    bdl.rvm.store .*\n    bdl.tile.end\n)(    bdl.rvm.load <reg = 8,.*\n)",
    r"\2\1",
)
reject_edit(joined, r"    bdl.rvm.store <reg = 15,.*\n", "")
reject_edit(joined, r"(bdl.rvm.mma <reg = 8, lhs = )0", r"\g<1>1")
reject_edit(joined, r"(bdl.tile.begin <delta = )-1", r"\g<1>1")
reject_edit(joined, r"    bdl.rvm.arrive <id = 2>\n", "")
# A future E2 arrival cannot unlock a wait already issued by the E6.
reject_edit(
    joined,
    r"(    bdl.event.bind <id = 2>\n)(    bdl.rvm.arrive <id = 2>\n)",
    r"\1    bdl.event.wait <id = 2, count = 1, first = false>\n\2",
)
reject_edit(
    joined,
    r"(    bdl.tile.begin <delta = 2>\n(?:    bdl.event.*\n){4})    bdl.rvm.mma .*\n",
    r"\1",
)
reject_edit(joined, "acc_handoff = 2", "acc_handoff = 1")
reject_edit(pinned, 'order = "nm"', 'order = "mn"')
reject_edit(pinned, "resident = true", "resident = false")
reject_edit(pinned, "inplace = false", "inplace = true")
reject_edit(pinned, "m = 256 :", "m = 255 :")

for bad in (partial, schedule(64, 65, 256), schedule(33, 128, 256)):
    run(bad, mapper(direct_cd=True), reject=True)
for initial in ("zero", "inplace"):
    run(
        schedule(64, 128, 256, initial=initial),
        mapper(direct_cd=True),
        reject=True,
    )
for bad in (schedule(64, 64, 256), schedule(64, 128, 256, "mn")):
    run(bad, mapper(pin_first_a=True), reject=True)

for options in (
    {"pin_first_a": True, "resident": False},
    {"pin_first_a": True, "banks": "split"},
    {"pin_first_a": True, "input_events": "split", "acc_handoff": 0},
    {"acc_handoff": -1},
    {"acc_handoff": 4},
    {"last_use": "false"},
    {"input_events": "split"},
    {"input_stages": 2, "prefetch_at": 24},
    {"tile_n": 32, "acc_handoff": 1, "acc_groups": 2},
    {"tile_n": 32, "acc_handoff": 0, "groups": 2},
    {"prefetch_at": 2},
    {"writeback_wait_at": 2},
    {"drain_at": 2},
    {"writeback_at": 57},
):
    run(ir, mapper(**options), reject=True)
