# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Isolate physical Event placement from the logical ARef schedule."""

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
from simulator import Machine

OPT = Path(os.environ["BUDDY_OPT"])


def run(source, *passes, error=None, tool=OPT):
    result = subprocess.run(
        [tool, *passes], text=True, input=source, capture_output=True
    )
    if error:
        assert result.returncode == 1 and error in result.stderr, result.stderr
    else:
        assert result.returncode == 0, result.stderr
    return result


def scheduled(k=256, relu=False):
    return run(
        gemm.source(65, 33, k, "nk", "separate", relu),
        "--aref-tile-gemm",
        "--kernel-contract-annotate",
        "--convert-contract-to-aref",
        "--aref-optimize",
        "--aref-schedule=pipeline=both order=nm",
        "--aref-schedule-verify",
    ).stdout


def emit(ir, options=""):
    result = run(
        ir, f"--bdl-map={options}", "--bdl-plan-verify", "--bdl-print-plan"
    )
    bdl = run(result.stdout, "--bdl-emit", "--bdl-verify").stdout
    plan = json.loads(result.stderr)
    reread = run(bdl, "--bdl-verify", "--bdl-print-plan")
    assert json.loads(reread.stderr) == plan
    return bdl, plan


ir = scheduled()
original, base = emit(ir)
assert "event_consumer" not in original
assert emit(ir, "wait-placement=original event-consumer=rvm") == (
    original,
    base,
)
data = gemm.inputs(base, 7)
reference = gemm.reference(base, *data)
for placement in ("original", "early-input", "late-write", "edges"):
    for port in ("rvm", "rvv"):
        bdl, plan = emit(
            ir, f"event-consumer={port} wait-placement={placement}"
        )
        assert plan["stats"] == base["stats"]
        assert plan.get("event_consumer", "rvm") == port
        c = run(bdl, "--bdl-to-c", tool=OPT.with_name("buddy-translate")).stdout
        assert ("#define BDL_RVV_EVENTS 1" in c) == (port == "rvv")
        assert (c.index("bdl_wait(0") < c.index("bdl_mload_c")) == (
            placement in ("early-input", "edges")
        )
        assert (c.index("bdl_wait(3") > c.rindex("bdl_mstore")) == (
            placement in ("late-write", "edges")
        )
        assert c.index("bdl_wait(3") < c.index("bdl_m_arrive(2")
        assert [i for i in plan["program"] if i["op"].startswith("rvm.")] == [
            i for i in base["program"] if i["op"].startswith("rvm.")
        ]
        actual, _ = Machine(plan, *data, queue_limit=1).run()
        np.testing.assert_array_equal(actual, reference)

for options, error in (
    ("wait-placement=unknown", "unknown wait placement"),
    ("event-consumer=unknown", "unknown event consumer"),
    ("event-consumer=rvv mode=merge-ab-drain", "RVV event consumer requires"),
    ("event-consumer=rvv depth=1", "RVV event consumer requires"),
    ("wait-placement=edges tile-k=128", "single-panel cross-tile"),
):
    run(ir, f"--bdl-map={options}", error=error)
run(
    scheduled(relu=True),
    "--bdl-map=event-consumer=rvv",
    error="RVV event consumer requires",
)
bdl, _ = emit(ir, "event-consumer=rvv")
run(
    bdl.replace('event_consumer = "rvv"', 'event_consumer = "unknown"'),
    "--bdl-verify",
    error="unknown event consumer",
)
run(
    bdl.replace('mode = "double-buffer"', 'mode = "merge-ab-drain"'),
    "--bdl-verify",
    error="RVV event consumer requires",
)
# A vector consumer cannot license reuse of input slots or a D writeback
# without the explicit E2 producer and its complete acknowledgement.
for k, error in (
    (256, "return before final DMA completion"),
    (768, "SPM overwrite"),
):
    bdl, _ = emit(scheduled(k), "event-consumer=rvv")
    broken, n = re.subn(
        r"    bdl.event.bind <id = 2>\n(?:.*\n){5}", "", bdl, count=1
    )
    assert n == 1
    run(broken, "--bdl-verify", error=error)

deferred = "event-consumer=rvv defer-drain=true"
run(ir, "--bdl-map=defer-drain=true", error="deferred drain requires")
run(scheduled(257), f"--bdl-map={deferred}", error="deferred drain requires")
bdl, plan = emit(ir, deferred)
assert plan["stats"] == base["stats"] and plan["defer_drain"]
assert bdl.index("bdl.rvm.mma") < bdl.index("bdl.event.wait <id = 2")
assert bdl.index("bdl.event.wait <id = 2") < bdl.index(
    "bdl.tile.begin <delta = 1>"
)
assert bdl.index("bdl.rvm.arrive") < bdl.rindex("bdl.event.wait <id = 2")
assert bdl.rindex("bdl.event.wait <id = 2") < bdl.rindex("bdl.dma.store")
for limit in (0, 1, 3):
    actual, _ = Machine(plan, *data, queue_limit=limit).run()
    np.testing.assert_array_equal(actual, reference)

# Dropping the previous-tile handshake exposes slots to prefetch. Moving
# m.arrive one store too early would omit the last microtile from the drain.
for pattern, replacement, error in (
    (
        r"    bdl.tile.begin <delta = -1>\n    bdl.event.wait <id = 2.*\n(?:.*\n){4}",
        "",
        "reuses slots before the previous E2 unbind",
    ),
    (
        r"(    bdl.rvm.store .*\n)(    bdl.event.bind <id = 2>\n    bdl.rvm.arrive .*\n)",
        r"\2\1",
        "deferred drain before all matrix stores",
    ),
    (
        r"(    bdl.tile.begin <delta = 2>\n)    bdl.event.wait <id = 2.*\n(?:.*\n){3}",
        r"\1",
        "D DMA before RVM/RVV completion",
    ),
):
    broken, n = re.subn(pattern, replacement, bdl, count=1)
    assert n == 1
    run(broken, "--bdl-verify", error=error)

# Retire at the last MMA so both E3 guards can move past the current
# m.arrive without violating retire_at. The previous tile's DMA must
# still be rejected while the current tile has an outstanding E2.
guards = re.findall(
    r"    bdl\.tile\.begin <delta = -?1>\n.*?    bdl\.tile\.end\n", bdl, re.S
)
drain, prefetch, submit, confirm = guards
broken = re.sub(r"retire_at = \d+", "retire_at = 32", bdl)
for guard in guards:
    broken = broken.replace(guard, "", 1)
stores = broken.index("    bdl.rvm.store")
final = broken.index("    bdl.tile.begin <delta = 2>")
broken = (
    broken[:stores]
    + drain
    + prefetch
    + broken[stores:final]
    + submit
    + confirm
    + broken[final:]
)
run(broken, "--bdl-verify", error="DMA before deferred E2 acknowledgement")
