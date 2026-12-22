# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check offline Chrome trace intervals against the dynamic E6 model."""

import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples/BDLv1Mini/tools")
)
from physical_machine import simulate_stream
from physical_timeline import write_trace

report = simulate_stream(
    [
        {"op": "dma.load", "bytes": 1024, "addr": 0, "event": 1},
        {"op": "m.wfe", "event": 1},
        {"op": "m.clear", "event": 1},
        {"op": "m.csr", "event": 1},
        {"op": "event.unbind", "event": 1},
        {"op": "m.mma", "lhs": 0, "rhs": 1, "reg": 8, "work": 8192},
        {"op": "m.mma", "lhs": 0, "rhs": 1, "reg": 9, "work": 8192},
        {"op": "v.wfe", "event": 2},
    ],
    {"advance_window": 2, "matrix_macs": 512, "mma_latency": 36},
    arrivals={2: [0]},
)
with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / "report.json"
    src.write_text(json.dumps(report, sort_keys=True))
    out = Path(tmp) / "trace.json.gz"
    subprocess.run(
        [
            sys.executable,
            Path(sys.path[0]) / "physical_timeline.py",
            src,
            "-o",
            out,
        ],
        check=True,
    )
    with gzip.open(out, "rt") as handle:
        trace = json.load(handle)
    empty = Path(tmp) / "empty.json"
    write_trace(simulate_stream([]), empty)
    assert [e["ph"] for e in json.loads(empty.read_text())["traceEvents"]] == [
        "M"
    ]
    try:
        write_trace({"offline_estimate": False}, empty)
    except ValueError as exc:
        assert "offline" in str(exc)
    else:
        raise AssertionError("board data accepted as model cycles")

assert "offline estimated cycles" in trace["metadata"]["timebase"]
assert trace["metadata"]["metrics"] == report["metrics"]
events = trace["traceEvents"]
names = {e["tid"]: e["args"]["name"] for e in events if e["ph"] == "M"}
rows = report["instructions"]
issues = [e for e in events if e.get("cat") == "issue"]
assert [e["args"] for e in issues] == rows
assert issues[0]["ts"] == issues[1]["ts"]
assert names[issues[0]["tid"]] != names[issues[1]["tid"]]
for e in events:
    if e.get("cat") == "unit":
        row = rows[e["args"]["sequence"]]
        assert names[e["tid"]] == row["unit"]
        assert e["ts"] == row["start"] and e["args"]["finish"] == row["finish"]
        assert e["dur"] == row.get("port_free", row["finish"]) - row["start"]
first, second = [
    e for e in events if e.get("cat") == "unit" and e["name"] == "m.mma"
]
assert first["dur"] == second["dur"] == 16
assert first["ts"] + first["dur"] == second["ts"] < first["args"]["finish"]
wait, ready = [e for e in events if e.get("cat") == "wait"]
assert wait["name"] == "E1 gen 0" and wait["ts"] == rows[1]["start"]
assert wait["dur"] == report["metrics"]["stalls"]["event_wait"] > 0
assert wait["args"]["retire"] < wait["args"]["finish"]
assert ready["ph"] == "i" and ready["ts"] == rows[-1]["start"]
stalls = [e for e in events if e.get("cat") == "stall"]
assert stalls and all(
    e["ts"] + e["dur"] == rows[e["args"]["sequence"]]["issue"] for e in stalls
)
samples = [e for e in events if e["ph"] == "C"]
expected = []
for t in range(report["metrics"]["cycles"] + 1):
    active = sum(i["issue"] <= t < i["retire"] for i in rows)
    if not expected or expected[-1][1] != active:
        expected.append((t, active))
assert [(e["ts"], e["args"]["outstanding"]) for e in samples] == expected
