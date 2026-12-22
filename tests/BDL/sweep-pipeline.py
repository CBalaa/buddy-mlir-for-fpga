# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Exercise logical policy sweeps, physical fallback and offline metrics."""

import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS = Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools"


def sweep(*options, m=17):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        subprocess.run(
            [
                sys.executable,
                TOOLS / "sweep.py",
                "--build",
                Path(os.environ["BUDDY_OPT"]).resolve().parents[1],
                "--shape",
                str(m),
                "65",
                "257",
                "--relu",
                "--simulate",
                "-o",
                out,
                *options,
            ],
            check=True,
        )
        report = json.loads((out / "sweep.json").read_text())
        assert report["board_measurements"] == []
        assert report["distinct_programs"] == report["distinct_simulations"]
        rows = report["estimates"]
        assert all(r["simulated"] for r in rows)
        with (out / "sweep.csv").open() as f:
            assert list(csv.DictReader(f)) == [
                {k: "" if v is None else str(v) for k, v in r.items()}
                for r in rows
            ]
        return rows


# Without a policy the original scan still enumerates three issue modes.
legacy = sweep()
assert [r["mode"] for r in legacy] == [
    "serial",
    "double-buffer",
    "merge-ab-drain",
]
assert all("ideal_cycles" not in r for r in legacy)

policies = ["serial", "intra", "inter", "both"]
rows = sweep("--pipeline", *policies, "--order", "auto")
assert [r["request_pipeline"] for r in rows] == policies
for row in rows:
    assert row["request_mode"] == row["request_order"] == "auto"
    assert row["pipeline"] == row["request_pipeline"]
    assert row["offline_estimate"] and row["comparable"]
    assert row["efficiency"] == row["ideal_cycles"] / row["physical_cycles"]
    for model in ("ideal", "physical"):
        for unit in ("copy", "matrix", "vector"):
            assert 0 < row[f"{model}_{unit}_utilization"] <= 1
    if row["pipeline"] in ("inter", "both"):
        # Three column tiles and one row tile share A.
        assert row["ideal_order"] == row["order"] == "mn"
        assert row["resident"]

# Vary physical depth and panel width without changing the ideal graph.
rows = sweep(
    "--pipeline",
    "both",
    "--order",
    "nm",
    "mn",
    "--mode",
    "merge-ab-drain",
    "--depth",
    "1",
    "2",
    "--tile-k",
    "128",
)
assert len(rows) == 4 and all(row["retiled"] for row in rows)
for order in ("nm", "mn"):
    shallow, deep = [row for row in rows if row["request_order"] == order]
    assert shallow["ideal_cycles"] == deep["ideal_cycles"]
    assert shallow["pipeline"] == shallow["mode"] == "serial"
    assert shallow["adjusted"] and "pipeline" in shallow["adjustments"]
    assert deep["pipeline"] == "both" and deep["mode"] == "merge-ab-drain"
    assert deep["order"] == order and not deep["adjusted"]

(empty,) = sweep("--pipeline", "inter", m=0)
assert empty["pipeline"] == "serial" and empty["request_order"] == "nm"
assert empty["efficiency"] is None and empty["reason"] == "empty schedule"
