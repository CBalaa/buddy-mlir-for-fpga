# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check finite channel reuse using only the ordinary Empty/Full protocol."""

import json
import os
import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools")
)
import aref_replay
import gemm

EXAMPLES = Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini"


def run(source, *passes):
    result = subprocess.run(
        [os.environ["BUDDY_OPT"], *passes],
        input=source,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return result


def check_reuse(report):
    tasks = {task["id"]: task for task in report["tasks"]}
    generations = {}
    returns = {}
    reused = set()
    for event in report["states"]:
        slot = event["chunk"], event["buffer"]
        generation = event["generation"]
        if event["kind"] == "release":
            returns.setdefault((*slot, generation), []).append(event["id"])
        elif event["kind"] == "reserve":
            if slot in generations:
                prior_returns = returns[(*slot, generations[slot])]
                reservation = tasks[event["id"]]
                assert prior_returns
                assert set(prior_returns).issubset(reservation["deps"])
                assert all(
                    tasks[ident]["end"] <= reservation["start"]
                    for ident in prior_returns
                )
                reused.add(slot[1])
            generations[slot] = generation
    # Twelve tail-inclusive outputs wrap every configured lane at least twice.
    assert any(name.startswith("ACC") for name in reused)


def check(
    window,
    depth,
    reuse,
    *,
    initial,
    order,
    relu,
    layout="kn",
    k=65,
    machine=None,
):
    m, n = 35, 49
    options = (
        "tile-m=16 tile-n=16 panel-k=32 pipeline=both "
        f"window={window} depth={depth} reuse={str(reuse).lower()} order={order}"
    )
    if machine:
        options += f" machine={machine}"
    result = run(
        gemm.source(m, n, k, layout, initial, relu),
        "--aref-tile-gemm=panel-k=32",
        "--kernel-contract-annotate",
        "--kernel-contract-verify",
        "--convert-contract-to-aref=" + options,
        "--aref-verify",
        "--aref-simulate=check-functional=true",
        "--aref-print-schedule",
    )
    assert "aref.wait_store" not in result.stdout
    report = json.loads(result.stderr)
    assert all(task["kind"] != "wait_store" for task in report["tasks"])
    plan = {
        "m": m,
        "n": n,
        "k": k,
        "nk": layout != "kn",
        "init": initial != "zero",
        "relu": relu,
    }
    data = gemm.inputs(plan, 42)
    checks = aref_replay.validate(
        report, plan, data, gemm.reference(plan, *data)
    )
    assert checks["matched"] == m * n
    assert checks["tiles"] == 12
    assert checks["counts"]["store"] == 12
    assert checks["counts"].get("matmul", 0) == 12 * ((k + 31) // 32)
    check_reuse(report)
    if machine:
        for engine in ("loader", "storer", "rvm"):
            issuers = {
                task["issuer"]
                for task in report["tasks"]
                if task["engine"] == engine
            }
            assert len(issuers) == 2, (engine, issuers)

    lowered = run(
        result.stdout,
        "--aref-assign-stage-phase",
        "--aref-verify",
        "--aref-simulate=check-functional=true",
        "--aref-lower",
        "--aref-verify",
    ).stdout
    for role in ("empty", "full"):
        assert f'aref.barrier_role = "{role}"' in lowered
    assert "aref.wait_barrier" in lowered
    assert "aref.arrive_barrier" in lowered
    assert "!aref.token" not in lowered
    assert "aref.wait_store" not in lowered
    assert "aref.arrive_store_barrier" not in lowered
    assert "store_completion" not in lowered


# Cover every depth/window/reuse combination while varying initialization,
# traversal, activation and the B layout without a large Cartesian product.
for index, (window, depth, reuse) in enumerate(
    product((1, 2, 4), (1, 2), (False, True))
):
    check(
        window,
        depth,
        reuse,
        initial=("zero", "inplace", "separate")[index % 3],
        layout=("kn", "nk", "strided")[index % 3],
        order="mn" if index % 2 else "nm",
        relu=index % 3 != 0,
    )

# Zero K still reuses output slots and completes initialization and writeback.
for initial, relu, window, depth, order in (
    ("zero", False, 1, 1, "nm"),
    ("zero", True, 2, 2, "mn"),
    ("separate", True, 4, 1, "nm"),
):
    check(
        window,
        depth,
        True,
        initial=initial,
        relu=relu,
        order=order,
        k=0,
    )

# Independent issuers share one copy unit. Exercise multiple consumers and
# repeated lane reuse without relying on any additional completion wait.
with tempfile.TemporaryDirectory() as temporary:
    machine = json.loads((EXAMPLES / "machines/ideal.json").read_text())
    machine["resources"]["copy"].update(
        num_issuers=2, num_storers=2, num_units=1
    )
    for name in ("matrix", "vector"):
        machine["resources"][name].update(num_issuers=2, num_units=2)
    path = Path(temporary) / "machine.json"
    path.write_text(json.dumps(machine))
    for window, depth, reuse, initial, relu, order, layout in (
        (2, 1, False, "inplace", True, "mn", "kn"),
        (4, 2, True, "separate", True, "nm", "nk"),
        (4, 1, True, "zero", False, "mn", "strided"),
    ):
        check(
            window,
            depth,
            reuse,
            initial=initial,
            relu=relu,
            order=order,
            layout=layout,
            machine=path,
        )
