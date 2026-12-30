# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check GEMM schedule selection and the static BDL lifetime proofs."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools")
)
import gemm
from bdl_stream import Program

OPT = Path(os.environ["BUDDY_OPT"])
prove_lifetimes = runpy.run_path(
    str(Path(__file__).with_name("column-handoff.py"))
)["prove_lifetimes"]


def run(source, *passes, tool=OPT, reject=False):
    proc = subprocess.run(
        [tool, *passes], input=source, text=True, capture_output=True
    )
    assert proc.returncode == int(reject), (passes, proc.stderr)
    return proc


def compile_plan(m, n, k, options, reject=False):
    src = gemm.source(m, n, k, "nk", "separate")
    return run(
        src,
        "--aref-tile-gemm",
        "--kernel-contract-annotate",
        "--convert-contract-to-aref=pipeline=both order=nm",
        f"--bdl-plan=pipeline=both {options}".rstrip(),
        "--bdl-plan-verify",
        "--bdl-emit",
        reject=reject,
    )


def emit(m, n, k, options=""):
    bdl = compile_plan(m, n, k, options).stdout
    result = run(bdl, "--bdl-verify", "--bdl-print-plan")
    run(bdl, "--bdl-to-c", tool=OPT.with_name("buddy-translate"))
    plan = json.loads(result.stderr)
    if "gemm-schedule=legacy" in options:
        assert "gemm_schedule" not in bdl and "gemm_schedule" not in plan
    else:
        assert (
            'gemm_schedule = "auto"' in bdl and plan["gemm_schedule"] == "auto"
        )
    return bdl, plan


def reject(bdl, before, after, reason):
    assert before in bdl
    invalid = bdl.replace(before, after, 1)
    error = run(invalid, "--bdl-verify", reject=True).stderr
    assert reason in error, error


def move_before(bdl, source, target, reason):
    lines = bdl.splitlines()
    src = next(i for i, line in enumerate(lines) if source in line)
    dst = next(i for i, line in enumerate(lines) if target in line)
    assert dst < src
    old = lines[dst : src + 1]
    reject(bdl, "\n".join(old), "\n".join(old[-1:] + old[:-1]), reason)


# Only a single stripe filling one pair of output slots has no steady
# iteration. Keep the first wait after all inputs and configuration.
for m, n, k in ((64, 64, 64), (96, 64, 64), (64, 128, 64), (64, 64, 128)):
    bdl = compile_plan(m, n, k, "").stdout
    c = run(bdl, "--bdl-to-c", tool=OPT.with_name("buddy-translate")).stdout
    assert c.count("bdl_config();") == 1
    if (m, n, k) != (64, 64, 64):
        assert "#pragma GCC unroll" not in c
        # The noinline steady-state body can be defined before the entry.
        # Check execution order starting from the public entry point.
        entry = c.split("void bdl_program(void) {", 1)[1]
        assert entry.index("bdl_config();") < entry.index("bdl_bind(0)")
        if "void bdl_program_body(void)" in c:
            assert entry.index("bdl_bind(0)") < entry.index(
                "bdl_program_body();"
            )
        continue
    assert "#pragma GCC unroll 2\n    for (uintptr_t m" in c
    for role in "cab":
        assert (
            c.index(f"bdl_dma_{role}(")
            < c.index("bdl_config();")
            < c.index("bdl_wait(0,")
        )
    config = "    bdl.rvm.config\n"
    reject(bdl, config, "", "expected initial RVM configuration")
    reject(bdl, config, config * 2, "expected first-panel input producers")
    move_before(
        bdl,
        "bdl.rvm.config",
        "bdl.dma.load",
        "RVM configuration interrupts initial DMA group",
    )


# With two K steps the previous D transfer may finish in parallel with
# the current final MMAs and stores. Both E3 waits must keep their owner.
for m, n in ((64, 64), (96, 128)):
    short, plan = emit(m, n, 64)
    stream = Program(plan)
    part = next(s for s in stream.sections if s.delta == 2)
    tail = [
        (stream.ordinal(i, j), insn["op"], insn["id"])
        for _, i, j, insn in stream.resolve(stream.total - 1, part)
    ]
    last = stream.total - 1
    assert (
        tail[:16] == [(last, "rvm.mma", 0)] * 8 + [(last, "rvm.store", 0)] * 8
    )
    assert [x for x in tail if x[1] == "event.wait"] == [
        (last - 1, "event.wait", 3),
        (last, "event.wait", 2),
        (last, "event.wait", 3),
    ]
prefix, tail = short.split("bdl.tile.begin <delta = 2>\n")
lines = tail.splitlines(keepends=True)
reject(
    short,
    tail,
    "".join(lines[16:20] + lines[:16] + lines[20:]),
    "final D stores must precede",
)
reject(short, tail, "".join(lines[:16] + lines[20:]), "missing previous E3")


# With longer reductions, spare A registers allow column-wise handoff.
# Prove each Acc's increasing K chain and every M definition's readers,
# without requiring one fixed prefix of C seeds or a fixed MMA interleave.
for m, n, k in ((128, 128, 128), (256, 256, 256), (96, 128, 128)):
    joined, plan = emit(m, n, k)
    assert (plan["tm"], plan["tn"], plan["tk"]) == (32, 64, k)
    assert plan["banks"] == "colored" and plan["acc_handoff"] == 2
    assert plan["resources"]["m_registers"] == 8
    ops = plan["program"]
    guard = None
    old_stores, old_store_positions, current_mmas = [], [], []
    for position, issue in enumerate(ops):
        if issue["op"] == "tile.begin":
            guard = issue["delta"]
        elif issue["op"] == "tile.end":
            guard = None
        elif guard == -1 and issue["op"] == "rvm.store":
            old_stores.append(issue["reg"])
            old_store_positions.append(position)
        elif issue["op"] == "rvm.mma":
            if guard is None:
                current_mmas.append(position)
    assert old_stores == [8, 12, 9, 13, 10, 14, 11, 15]
    assert min(current_mmas) < max(old_store_positions)
    proof = prove_lifetimes(plan)
    assert proof["ordered_k_updates"] == m * n * k // 8192

# Preserve guards and instruction counts while violating physical lifetimes.
move_before(
    joined,
    "bdl.rvm.load <reg = 2,",
    "bdl.tile.begin <delta = -1>",
    "physical M register overwritten",
)
move_before(
    joined,
    "bdl.rvm.load <reg = 8,",
    "bdl.tile.begin <delta = -1>",
    "Acc overwritten before preceding store",
)
reject(joined, "lhs = 6", "lhs = 7", "MMA role, K step or destination")
reject(
    joined, 'gemm_schedule = "auto"', 'gemm_schedule = "bad"', "unknown GEMM"
)


# Explicitly disable panel overlap to exercise the ordinary two-panel
# schedule. A alternates between two pairs, B feeds both rows in order.
for m, n in ((512, 512), (96, 128)):
    bdl, plan = emit(m, n, 512, "panel-pipeline=off event-consumer=rvv")
    assert plan["resources"]["m_registers"] == 8
    assert plan["resources"]["k_panels"] == 2
    ops = plan["program"]
    pairs = [8, 12, 9, 13, 10, 14, 11, 15]
    assert [x["reg"] for x in ops if x["op"] == "rvm.store"] == pairs
    assert [x["reg"] for x in ops if x["op"] == "rvm.mma"] == pairs * 16
    assert [
        x["reg"] for x in ops if x["op"] == "rvm.load" and x["role"] == "A"
    ] == [0, 1, 6, 7] * 8
reject(bdl, "rvm.load <reg = 6,", "rvm.load <reg = 0,", "register group")


# The policy is optional for older programs. Explicit geometry and legacy
# requests must not silently acquire cross-tile Acc handoff or new waits.
_, legacy = emit(128, 128, 128, "gemm-schedule=legacy")
assert "acc_handoff" not in legacy
assert (legacy["tn"], legacy["tk"], legacy["groups"]) == (32, 256, 2)
_, fixed = emit(96, 128, 128, "tile-n=32 tile-k=64 groups=2 event-consumer=rvm")
assert (fixed["tn"], fixed["tk"], fixed["groups"]) == (32, 64, 2)
assert (
    "acc_handoff" not in fixed and fixed.get("event_consumer", "rvm") == "rvm"
)
_, edge = emit(97, 128, 128)
assert "acc_handoff" not in edge and edge["tn"] == 32
# Two requested groups would need 12 M registers on a 32x64 tile.
# Retain both groups by leaving the column geometry at 32.
_, dual = emit(96, 128, 128, "groups=2")
assert (dual["tm"], dual["tn"], dual["groups"]) == (32, 32, 2)
assert dual["resources"]["m_registers"] == 8
assert "acc_handoff" not in dual
_, default = emit(96, 128, 512)
assert default["panel_pipeline"] == "overlap"
_, explicit = emit(96, 128, 512, "gemm-schedule=auto")
assert explicit == default
_, ordinary = emit(96, 128, 512, "panel-pipeline=off")
assert "panel_pipeline" not in ordinary
assert ordinary["resources"]["m_registers"] == 6

# Each request on its own suppresses the corresponding automatic choice.
for option in (
    "event-consumer=rvm",
    "resident=false",
    "defer-drain=false",
    "banks=split",
):
    _, fixed = emit(96, 128, 128, option)
    assert "acc_handoff" not in fixed and fixed["banks"] == "split"
    assert fixed.get("event_consumer", "rvm") == "rvm"
    assert fixed["resident"] == (option != "resident=false")
    assert not fixed.get("defer_drain")

for option in ("tile-k=0", "gemm-schedule=unsupported"):
    compile_plan(96, 128, 128, option, reject=True)
