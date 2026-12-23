# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Sweep issue positions and rank distinct programs with offline V2 timing."""

import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS = Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools"
BUILD = Path(os.environ["BUDDY_OPT"]).resolve().parents[1]
DEFER = (
    "--event-consumer",
    "rvv",
    "--defer-drain",
    "--pipeline",
    "both",
    "--mode",
    "double-buffer",
)


def sweep(*options, error=None, shape=(65, 33, 256), mma=192):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        result = subprocess.run(
            [
                sys.executable,
                TOOLS / "sweep.py",
                "--build",
                BUILD,
                "--shape",
                *map(str, shape),
                "--layout",
                "nk",
                "--initial",
                "separate",
                "--simulate",
                "-o",
                out,
                *options,
            ],
            text=True,
            capture_output=True,
        )
        if error:
            assert result.returncode != 0 and error in result.stderr, result
            return
        assert not result.returncode, result.stderr
        report = json.loads((out / "sweep.json").read_text())
        assert not report["board_measurements"]
        rows = report["estimates"]
        with (out / "sweep.csv").open() as f:
            assert list(csv.DictReader(f)) == [
                {k: "" if v is None else str(v) for k, v in r.items()}
                for r in rows
            ]
        for row in rows:
            assert row["offline_estimate"] and row["simulated"]
            assert row["mma"] == mma
            assert row["physical_v2_efficiency"] == (
                row["ideal_cycles"] / row["physical_v2_cycles"]
            )
            assert 0 < row["physical_v2_mma_utilization"] <= 1
            assert 0 < row["physical_v2_issue_utilization"] <= 1
        info = report["metadata"]["physical_v2"]
        assert info["offline_estimate"] and info["source"] == "plan"
        assert (
            info["distinct_estimates"]
            == report["distinct_programs"]
            == report["distinct_simulations"]
        )
        return report


# A custom machine implies V2 timing, without selecting the new template.
with tempfile.TemporaryDirectory() as tmp:
    override = Path(tmp) / "Machine.json"
    override.write_text('{"advance_window": 7}')
    original = sweep(*DEFER, "--physical-machine-v2", override)
    assert original["metadata"]["physical_v2"]["machine"]["advance_window"] == 7
    assert "drain_at" not in original["estimates"][0]

# With two slots a prefetch preceding the previous drain is illegal. With
# three slots it can run before E2. The repeated option exercises deduplication.
result = sweep(
    *DEFER,
    "--top-v2",
    "2",
    "--drain-at",
    "4",
    "--prefetch-at",
    "1",
    "4",
    "4",
    "--writeback-at",
    "32",
    "--writeback-wait-at",
    "8",
    "--input-stages",
    "2",
    "3",
    "--input-events",
    "split",
    "merged",
)
assert len(result["estimates"]) == 10
assert len(result["rejected"]) == 2
assert all("E2" in r["reason"] for r in result["rejected"])
unique = {}
for row in result["estimates"]:
    assert row["event_consumer"] == "rvv" and row["defer_drain"]
    assert row["request_drain_at"] == row["drain_at"] == 4
    assert row["request_writeback_at"] == row["writeback_at"] == 32
    assert row["request_writeback_wait_at"] == row["writeback_wait_at"] == 8
    assert row["prefetch_at"] == 4 or row["input_stages"] == 3
    assert row["sync"] == (24 if row["input_events"] == "split" else 18)
    unique.setdefault(row["program_sha256"], row)
assert len(unique) == 6
assert (
    result["top_v2"]
    == sorted(unique.values(), key=lambda r: r["physical_v2_cycles"])[:2]
)

# Interleaving the old D stores with the new C loads needs distinct Acc sets.
result = sweep(
    *DEFER, "--timing-v2", "--acc-groups", "1", "2", "--interleave-cd"
)
(row,) = result["estimates"]
assert row["interleave_cd"] and row["acc_groups"] == 2
assert len(result["rejected"]) == 1
assert row["drain_at"] == row["prefetch_at"] == row["writeback_at"] == 1
result = sweep(
    *DEFER, "--pipeline", "inter", "--top-v2", "1", "--drain-at", "8"
)
(row,) = result["top_v2"]
assert row["pipeline"] == "inter" and row["drain_at"] == 8
sweep("--drain-at", "1", error="independent issue points require")
sweep(*DEFER, "--prefetch-at", "0", error="positive integer")
sweep(*DEFER, "--writeback-at", "33", error="outside the MMA range")

# One program for each legal combination. Pinning A needs coloring and
# per-Acc handoff needs last-use reloads. Direct C/D changes the device ABI.
result = sweep(
    *DEFER,
    "--top-v2",
    "4",
    "--tile-n",
    "64",
    "--groups",
    "1",
    "--resident",
    "true",
    "--drain-at",
    "24",
    "--prefetch-at",
    "4",
    "--writeback-at",
    "24",
    "--writeback-wait-at",
    "4",
    "--input-stages",
    "3",
    "--input-events",
    "merged",
    "--last-use",
    "true",
    "false",
    "--banks",
    "split",
    "colored",
    "--acc-handoff",
    "0",
    "2",
    "--pin-first-a",
    "true",
    "false",
    "--direct-cd",
    "true",
    "false",
    shape=(64, 128, 256),
    mma=256,
)
assert result["distinct_simulations"] == 18
assert len(result["rejected"]) == 14
for row in result["estimates"]:
    assert not row["adjusted"]
    assert not row["pin_first_a"] or row["banks"] == "colored"
    assert not row["acc_handoff"] or row["last_use"]
    assert row["dma_bytes"] == (120 if row["pin_first_a"] else 128) * 1024
