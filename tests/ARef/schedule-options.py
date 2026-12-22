# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Exercise the scheduler and its serialized machine through buddy-opt."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

SOURCE = """
func.func @queue(%src: memref<8xi8>) {
  %a = memref.alloca() : memref<8xi8>
  %b = memref.alloca() : memref<8xi8>
  %c = memref.alloca() : memref<8xi8>
  %d = memref.alloca() : memref<8xi8>
  %first = aref.copy %src to %a : memref<8xi8> to memref<8xi8>
  %blocked = aref.copy %a to %b after(%first : !aref.token) : memref<8xi8> to memref<8xi8>
  %free0 = aref.copy %src to %c : memref<8xi8> to memref<8xi8>
  %free1 = aref.copy %src to %d : memref<8xi8> to memref<8xi8>
  aref.await[%blocked, %free0, %free1]
  return
}
"""
VERIFY = "--aref-schedule-verify"
PRINT = "--aref-print-schedule"


def run(source, *passes, error=None):
    result = subprocess.run(
        [os.environ["BUDDY_OPT"], *passes],
        text=True,
        input=source,
        capture_output=True,
    )
    if error:
        assert result.returncode == 1 and error in result.stderr, result.stderr
    else:
        assert result.returncode == 0, result.stderr
    return result


def configure(text, error=None):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "machine.json"
        path.write_text(text)
        return run(
            SOURCE,
            f"--aref-schedule=machine={path}",
            VERIFY,
            PRINT,
            error=error,
        )


def schedule(**overrides):
    copy = {
        "latency": 8,
        "rate": 0,
        "issue_policy": "out_of_order",
        "window_size": 2,
        **overrides,
    }
    result = configure(json.dumps({"resources": {"copy": copy}}))
    data = json.loads(result.stderr)
    assert copy.items() <= data["machine"]["resources"]["copy"].items()
    return result.stdout, data


# The file is gone. Replaying the printed IR must reproduce all placements.
ir, report = schedule()
assert json.loads(run(ir, VERIFY, PRINT).stderr) == report
assert [t["issue"] for t in report["tasks"]] == [0, 8, 2, 3, 16]
assert report["metrics"]["makespan"] == report["metrics"]["critical_path"] == 16

# The blocked copy occupies the head until tick 8. A one-entry window
# prevents bypass, whereas a one-entry FIFO also prevents admission.
_, ordered = schedule(issue_policy="in_order")
_, narrow = schedule(window_size=1)
assert ordered["tasks"] == narrow["tasks"]
assert [t["issue"] for t in ordered["tasks"]] == [0, 8, 9, 10, 18]
_, fifo = schedule(queue_depth=1)
assert ordered["tasks"][2]["dispatch"] == 2
assert fifo["tasks"][2]["dispatch"] == 9
assert fifo["metrics"]["stalls"]["copy.fifo"] == 7
_, limited = schedule(max_inflight=1)
assert limited["metrics"]["stalls"]["copy.inflight"] > 0
assert limited["metrics"]["makespan"] == 32

# Two single-width issuers and one double-width issuer can each run
# the two independent copies concurrently when both units are available.
for issuers, width in ((2, 1), (1, 2)):
    _, parallel = schedule(num_units=2, num_issuers=issuers, issue_width=width)
    free = parallel["tasks"][2:4]
    assert {t["issue"] for t in free} == {1}
    assert {t["unit"] for t in free} == {0, 1}
    assert {t["issuer"] for t in free} == set(range(issuers))

configure("{", error="invalid ARef machine JSON")
configure('{"resources": {}}', error="expected ARef resources object")
for field, value in (
    ("num_units", 0),
    ("num_issuers", -1),
    ("issue_width", 0),
    ("queue_depth", 0),
    ("max_inflight", 0),
    ("window_size", 0),
    ("initiation_interval", 0),
    ("latency", "8"),
    ("rate", -1),
    ("unknown", 1),
    ("issue_policy", "random"),
):
    configure(
        json.dumps({"resources": {"copy": {field: value}}}),
        error="expected in_order or out_of_order"
        if field == "issue_policy"
        else f"invalid ARef machine field copy.{field}",
    )
for option in ("window=0", "depth=-1", "tile-m=0", "tile-n=0"):
    run(SOURCE, f"--aref-schedule={option}", error="invalid ARef tile size")
run(SOURCE, "--aref-schedule=order=k", error="expected nm or mn traversal")
run(SOURCE, "--aref-schedule=pipeline=bad", error="expected serial, intra")
run(SOURCE, VERIFY, error="expected a scheduled ARef function")

# Keep the MLIR syntactically valid and corrupt one serialized field at a time.
for before, after in (
    ("makespan = 16", "makespan = 15"),
    ("array<i64: 0, 2, 3, 1>", "array<i64: 0, 1, 2, 3>"),
    (r"latency\22:8", r"latency\22:9"),
    ('trace_digest = "', 'trace_digest = "0'),
):
    assert ir.count(before) == 1
    run(
        ir.replace(before, after),
        VERIFY,
        error="stale or malformed ARef schedule",
    )
