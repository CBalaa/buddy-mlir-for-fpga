# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check source dependencies and window boundaries separately from timing."""

import json
import os
import subprocess
from pathlib import Path

root = Path(os.environ["BUDDY_SRC_ROOT"])


def simulate(source=None, *passes, text=None):
    result = subprocess.run(
        [
            os.environ["BUDDY_OPT"],
            str(root / source) if text is None else "-",
            *passes,
            "--aref-verify",
            "--aref-print-schedule",
            "-o",
            os.devnull,
        ],
        text=True,
        input=text,
        stderr=subprocess.PIPE,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stderr)


def schedule_contract(source, options):
    return simulate(
        source,
        "--kernel-contract-annotate",
        f"--convert-contract-to-aref={options}",
    )


def closure(tasks, node):
    by_id = {t["id"]: t for t in tasks}
    pending = list(node["deps"])
    seen = set()
    while pending:
        ident = pending.pop()
        if ident not in seen:
            pending.extend(by_id[ident]["deps"])
            seen.add(ident)
    return seen


# A two-consumer multi-stream broadcast and a two-lap single-slot reuse need no
# GEMM annotations to be simulated.
broadcast, reuse = simulate("tests/ARef/readers.mlir")
assert [s["state"] for s in broadcast["states"]] == [
    "Producing",
    "Full",
    "Consuming",
    "Consuming",
    "Consuming",
    "Empty",
]
first, second = [n for n in reuse["tasks"] if n["kind"] == "reserve"]
release = next(n for n in reuse["tasks"] if n["kind"] == "release")
assert first["buffer"] == second["buffer"]
assert release["id"] in second["deps"]


# Intra-stream memory dependencies order dependent transfers without adding
# artificial edges from independent transfers on the same stream.
control = """
func.func @control(%src: memref<4xi8>) {
  aref.program machine({resources = {copy = {latency = 4 : i64, rate = 32 : i64}}}) {
    aref.with @loader {
      %a = memref.alloca() : memref<4xi8>
      %b = memref.alloca() : memref<4xi8>
      %c = memref.alloca() : memref<4xi8>
      memref.copy %src, %a : memref<4xi8> to memref<4xi8>
      memref.copy %src, %b : memref<4xi8> to memref<4xi8>
      memref.copy %b, %c : memref<4xi8> to memref<4xi8>
    }
  }
  return
}
"""
tasks = simulate(text=control)["tasks"]
x, y, z = [t for t in tasks if t["kind"] == "copy"]
assert x["id"] not in closure(tasks, y)
assert y["id"] in closure(tasks, z)
assert x["id"] not in closure(tasks, z)


def panels(tm, depth=2, pipeline="both", window=3):
    report = schedule_contract(
        "examples/BDLv1Mini/gemm/panels.mlir",
        f"pipeline={pipeline} window={window} tile-m={tm} tile-n=16 "
        f"depth={depth} reuse=true",
    )
    return report["tasks"]


def at(tasks, kind, m, n, panel=-1):
    return next(
        t
        for t in tasks
        if (t["kind"], t["m"], t["n"], t["panel"]) == (kind, m, n, panel)
    )


# Two stripes of two tiles each. With three live accumulator lanes allowed,
# only tile four (lane 0 wraparound) awaits lane 0's retired store before
# reusing lane 0's accumulator.
tasks = panels(16)
assert sum(t["kind"] == "load_b" for t in tasks) == 6
first_store = at(tasks, "store", 0, 0)["id"]
assert first_store not in closure(tasks, at(tasks, "matmul", 0, 1, 0))
assert first_store in closure(tasks, at(tasks, "matmul", 1, 1, 0))
first_dot = at(tasks, "matmul", 0, 0, 0)
peer = at(tasks, "matmul", 1, 0, 0)
assert first_dot["input_b"] == peer["input_b"]
assert peer["input_a"] not in closure(tasks, first_dot)

# The first shared B slot can be overwritten only after both consumers finish.
reuse_deps = closure(tasks, at(tasks, "load_b", 0, 0, 2))
assert {first_dot["id"], peer["id"]} <= reuse_deps
prefetch = at(tasks, "load_b", 0, 0, 1)
assert first_dot["id"] not in closure(tasks, prefetch)
assert first_dot["id"] in closure(tasks, at(tasks, "matmul", 0, 0, 1))

# The third prefetch gains an independent slot at depth three. A shared
# scratch allocation in the source still forces its own recurrence.
tasks = panels(16, depth=3)
assert at(tasks, "matmul", 0, 0, 0)["id"] not in closure(
    tasks, at(tasks, "load_b", 0, 0, 2)
)
tasks = schedule_contract(
    "tests/ARef/shared.mlir",
    "pipeline=both depth=3",
)["tasks"]
for kind in ("load_a", "load_b"):
    assert at(tasks, "matmul", 0, 0, 0)["id"] in closure(
        tasks, at(tasks, kind, 0, 0, 1)
    )

# A one-row grid cannot share B. Adjacent column tiles remain independent.
tasks = panels(32)
assert sum(t["kind"] == "load_b" for t in tasks) == 6
assert at(tasks, "store", 0, 0)["id"] not in closure(
    tasks, at(tasks, "matmul", 0, 1, 0)
)

# Separating the storer must preserve the single-output window. Even though
# A/B ring slots become empty before output writeback, the next output's
# loads and matrix seed may start only after the previous output is stored.
for pipeline, window in (
    ("serial", 3),
    ("intra", 3),
    ("both", 1),
    ("inter", 1),
):
    tasks = panels(16, pipeline=pipeline, window=window)
    first_store = at(tasks, "store", 0, 0)
    for kind, panel in (
        ("load_c", -1),
        ("load_a", 0),
        ("load_b", 0),
        ("matmul", 0),
    ):
        next_task = at(tasks, kind, 1, 0, panel)
        assert first_store["id"] in closure(tasks, next_task)
        assert first_store["end"] <= next_task["issue"]
