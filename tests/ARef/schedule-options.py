# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Exercise strict in-order simulation, machine overrides, and option checks."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools")
)
import gemm

QUEUE_IR = """
func.func @queue(%src: memref<8xi8>) {
  aref.program machine({
    name = "queue-test",
    engines = {loader = "copy"},
    resources = {
      copy = {num_units = 1 : i64, num_issuers = 1 : i64, queue_depth = 8 : i64, max_inflight = 12 : i64, issue_width = 1 : i64, initiation_interval = 1 : i64, latency = 8 : i64, rate = 0 : i64}
    }
  }) {
    aref.with @loader {
      %a = memref.alloca() : memref<8xi8>
      %b = memref.alloca() : memref<8xi8>
      %c = memref.alloca() : memref<8xi8>
      %d = memref.alloca() : memref<8xi8>
      memref.copy %src, %a : memref<8xi8> to memref<8xi8>
      memref.copy %a, %b : memref<8xi8> to memref<8xi8>
      memref.copy %src, %c : memref<8xi8> to memref<8xi8>
      memref.copy %src, %d : memref<8xi8> to memref<8xi8>
    }
  }
  return
}
"""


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


def simulate_with(ir_text, machine_obj=None, error=None):
    if machine_obj is None:
        res = run(
            ir_text, "--aref-verify", "--aref-print-schedule", error=error
        )
        return None if error else json.loads(res.stderr)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "machine.json"
        path.write_text(
            machine_obj
            if isinstance(machine_obj, str)
            else json.dumps(machine_obj)
        )
        res = run(
            ir_text,
            "--aref-verify",
            f"--aref-print-schedule=machine={path}",
            error=error,
        )
        return None if error else json.loads(res.stderr)


# 1. Strict in-order head-of-line blocking: copy(%a -> %b) sits at the FIFO head
# until tick 8, preventing independent copies to %c and %d from bypassing it.
ordered = simulate_with(QUEUE_IR)
assert ordered["machine"]["engines"]["loader"] == "copy"
assert "dma" not in ordered["machine"]["engines"]
assert ordered["machine"]["engines"]["storer"] == "copy"
assert ordered["machine"]["resources"]["copy"]["num_storers"] == 1
assert ordered["machine"]["resources"]["copy"]["num_units"] == 1
assert [t["issue"] for t in ordered["tasks"] if t["kind"] == "copy"] == [
    0,
    8,
    9,
    10,
]
assert ordered["metrics"]["makespan"] == 18
assert ordered["metrics"]["critical_path"] == 16

# 2. Changing stream instruction order changes execution timing without any
# dynamic reordering in --aref-simulate / --aref-print-schedule.
reordered_ir = QUEUE_IR.replace(
    "      memref.copy %a, %b : memref<8xi8> to memref<8xi8>\n"
    "      memref.copy %src, %c : memref<8xi8> to memref<8xi8>\n"
    "      memref.copy %src, %d : memref<8xi8> to memref<8xi8>",
    "      memref.copy %src, %c : memref<8xi8> to memref<8xi8>\n"
    "      memref.copy %src, %d : memref<8xi8> to memref<8xi8>\n"
    "      memref.copy %a, %b : memref<8xi8> to memref<8xi8>",
)
faster = simulate_with(reordered_ir)
assert [t["issue"] for t in faster["tasks"] if t["kind"] == "copy"] == [
    0,
    1,
    2,
    8,
]
assert faster["metrics"]["makespan"] == 16

# 3. Queue depth = 1 and max_inflight = 1 overrides on the same IR.
fifo = simulate_with(
    QUEUE_IR,
    {"resources": {"copy": {"latency": 8, "rate": 0, "queue_depth": 1}}},
)
assert ordered["tasks"][2]["dispatch"] == 2
assert fifo["tasks"][2]["dispatch"] == 9
assert fifo["metrics"]["stalls"]["copy.fifo"] == 7

limited = simulate_with(
    QUEUE_IR,
    {"resources": {"copy": {"latency": 8, "rate": 0, "max_inflight": 1}}},
)
assert limited["metrics"]["stalls"]["copy.inflight"] > 0
assert limited["metrics"]["makespan"] == 32

# 4. Double-width issuer issues independent copies together.
wide = simulate_with(
    reordered_ir,
    {
        "resources": {
            "copy": {"latency": 8, "rate": 0, "num_units": 2, "issue_width": 2}
        }
    },
)
assert [t["issue"] for t in wide["tasks"] if t["kind"] == "copy"] == [
    0,
    0,
    1,
    8,
]

# 5. Embedded machine survives deletion of machine.json and Contract attributes.
contract = run(
    gemm.source(64, 64, 64, "nk", "separate"),
    "--aref-tile-gemm=panel-k=64",
    "--kernel-contract-annotate",
).stdout
with tempfile.TemporaryDirectory() as tmp:
    mpath = Path(tmp) / "dual.json"
    mpath.write_text(
        json.dumps(
            {
                "resources": {
                    "copy": {
                        "num_units": 2,
                        "num_issuers": 2,
                        "latency": 4,
                        "rate": 32,
                    },
                    "matrix": {"latency": 1, "rate": 512},
                    "vector": {"latency": 1, "rate": 8},
                }
            }
        )
    )
    lowered = run(
        contract,
        f'--convert-contract-to-aref=panel-k=64 pipeline=both machine="{mpath}"',
        "--aref-verify",
        "--aref-print-schedule",
    )
    first_report = json.loads(lowered.stderr)

replayed = simulate_with(lowered.stdout)
assert replayed == first_report
assert first_report["machine"]["engines"]["loader"] == "copy"
assert "dma" not in first_report["machine"]["engines"]
assert 'loader = "copy"' in lowered.stdout
assert "aref.with @loader" in lowered.stdout
assert "@dma" not in lowered.stdout
assert 'storer = "copy"' in lowered.stdout
assert "num_storers = 1 : i64" in lowered.stdout
copies = [t for t in replayed["tasks"] if t["resource"] == "copy"]
assert {t["issuer"] for t in copies if t["engine"] == "loader"} == {0, 1}
# Reports retain the resource-wide FIFO indices used in schedule placements.
assert {t["issuer"] for t in copies if t["engine"] == "storer"} == {2}
assert all((t["engine"] == "storer") == (t["kind"] == "store") for t in copies)

# Incompatible topology override (shrinking num_issuers from 2 to 1) is rejected.
simulate_with(
    lowered.stdout,
    {"resources": {"copy": {"num_issuers": 1}, "matrix": {}, "vector": {}}},
    error="out of bounds",
)

# 6. Machine JSON and scheduler option validation (including OoO field rejection).
simulate_with(QUEUE_IR, "{", error="invalid ARef machine JSON")
simulate_with(
    QUEUE_IR, '{"resources": {}}', error="expected ARef resources object"
)
for field, value, expected_err in (
    ("num_units", 0, "invalid ARef machine field copy.num_units"),
    ("num_issuers", -1, "invalid ARef machine field copy.num_issuers"),
    ("num_storers", 0, "invalid ARef machine field copy.num_storers"),
    ("issue_width", 0, "invalid ARef machine field copy.issue_width"),
    ("queue_depth", 0, "invalid ARef machine field copy.queue_depth"),
    ("max_inflight", 0, "invalid ARef machine field copy.max_inflight"),
    (
        "initiation_interval",
        0,
        "invalid ARef machine field copy.initiation_interval",
    ),
    ("latency", "8", "invalid ARef machine field copy.latency"),
    ("rate", -1, "invalid ARef machine field copy.rate"),
    ("unknown", 1, "invalid ARef machine field copy.unknown"),
    ("issue_policy", "in_order", "out-of-order fields are unsupported"),
    ("issue_policy", "out_of_order", "out-of-order fields are unsupported"),
    ("window_size", 2, "out-of-order fields are unsupported"),
):
    simulate_with(
        QUEUE_IR,
        {"resources": {"copy": {field: value}}},
        error=expected_err,
    )

simulate_with(
    QUEUE_IR,
    {"resources": {"copy": {}, "matrix": {"num_storers": 1}}},
    error="invalid ARef machine field matrix.num_storers",
)
simulate_with(
    QUEUE_IR,
    {"engines": {"storer": "matrix"}, "resources": {"copy": {}, "matrix": {}}},
    error="engine 'storer' must bind to resource 'copy'",
)

# A loader alias still occupies the same FIFO. Only @storer uses the
# separate set of output indices. Neither can use the other's spare indices.
for stream, error in (
    ("@copy", "duplicate ARef issuer stream"),
    ("@loader[1]", "num_issuers = 1"),
    ("@storer[1]", "num_storers = 1"),
    ("@storer {} aref.with @storer[0]", "duplicate ARef issuer stream"),
):
    run(
        QUEUE_IR.replace(
            "aref.with @loader", f"aref.with {stream} {{}} aref.with @loader"
        ),
        error=error,
    )

for option in ("window=0", "depth=-1", "tile-m=0", "tile-n=0"):
    run(
        contract,
        f"--convert-contract-to-aref={option}",
        error="invalid ARef tile size",
    )
run(
    contract,
    "--convert-contract-to-aref=order=k",
    error="expected nm, mn or auto traversal",
)
run(
    contract,
    "--convert-contract-to-aref=pipeline=bad",
    error="expected serial, intra, inter or both",
)
