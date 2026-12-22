# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Test coverage of dynamic SPM generations independently of timing costs."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples/BDLv1Mini/tools")
)
import gemm
from physical_buffers import track
from physical_stream import expand


def trace(k, options, relu=False):
    result = subprocess.run(
        [
            os.environ["BUDDY_OPT"],
            "--aref-tile-gemm",
            "--kernel-contract-annotate",
            "--convert-contract-to-aref",
            "--aref-optimize",
            f"--bdl-plan={options}",
            "--bdl-plan-verify",
            "--bdl-emit",
            "--bdl-verify",
            "--bdl-print-plan",
            "-o",
            os.devnull,
        ],
        input=gemm.source(65, 33, k, relu=relu),
        text=True,
        capture_output=True,
        check=True,
    )
    plan = json.loads(result.stderr)
    # Distinct landmarks on purpose. A Completed sample reports no memory
    # completion, and observation can be much later than the event itself.
    instructions = list(expand(plan))
    for seq, inst in enumerate(instructions):
        start = seq * 10
        inst.update(
            sequence=seq,
            issue=start,
            accept=start + 1,
            dispatch=start + 2,
            start=start + 3,
            completed=start + 4,
            finish=start + 5,
            retire=start + 4,
            event_time=start + 6
            if inst["op"] in ("dma.load", "dma.store", "m.arrive")
            else None,
        )
    records = track(plan, instructions)
    counts = Counter()
    for row in records:
        assert row["generation"] == counts[row["buffer"]]
        counts[row["buffer"]] += 1
        assert not row["notes"], row
        states = row["states"]
        assert states["Producing"] < states["Full"] == row["write_complete"]
        assert (
            states["Full"]
            <= row["consumer_observed_ready"]
            <= states["Consuming"]
        )
        assert (
            states["Consuming"] < states["Empty"] == row["last_read_complete"]
        )
        assert states["Empty"] <= row["producer_observed_release"]
    assert len(records) == sum(
        i["op"].startswith("dma.") and "addr" in i for i in instructions
    )
    return plan, instructions, records


def first(items, **matches):
    return next(
        i for i in items if all(i.get(k) == v for k, v in matches.items())
    )


# Reusing event IDs must not associate observations with later bindings.
p, s, rows = trace(768, "mode=serial")
a = first(rows, role="A")
assert (
    a["ready_event_arrival"] == first(s, op="dma.load", role="A")["event_time"]
)
assert a["consumer_observed_ready"] == first(s, op="m.wfe", event=0)["finish"]
assert a["release_event_arrival"] == first(s, op="m.arrive")["event_time"]
assert a["producer_observed_release"] == first(s, op="m.csr", event=2)["finish"]
assert a["readers"] == 16
assert len([r for r in rows if r["buffer"] == "A0"]) == 18
first(s, op="dma.load", role="B")["event_time"] = None
first(s, op="m.csr", event=2)["finish"] = None
bad = first(track(p, s), role="A")
assert (
    bad["consumer_observed_ready"] is bad["producer_observed_release"] is None
)
assert bad["notes"] and bad["write_complete"] == a["write_complete"]

# Merged release is a drain implied by m.wfe and its scalar acknowledgement.
# E0 belongs to the *following* panel. Do not reuse its arrival as E2.
p, s, rows = trace(768, "mode=merge-ab-drain pipeline=intra")
a = first(rows, role="A")
assert (
    a["release_proof"] == "merge-ab-drain"
    and a["release_event_arrival"] is None
)
assert (
    a["producer_observed_release"]
    == [i["finish"] for i in s if i["op"] == "m.csr" and i["event"] == 0][1]
)

# A shared B stays live across three output tiles. Deferred E2 only covers
# the operations through its own arrival, even when the next tile has begun.
p, s, rows = trace(
    256, "pipeline=both mode=double-buffer event-consumer=rvv defer-drain=true"
)
b = first(rows, role="B")
assert b["readers"] == 3 * 16
assert (
    b["consumer_observed_ready"] == first(s, op="v.inquire", event=0)["finish"]
)
for i in range(3):
    a = first(rows, role="A", m=i, n=0)
    assert (
        a["release_event_arrival"] == first(s, op="m.arrive", m=i)["event_time"]
    )
    assert (
        a["producer_observed_release"]
        == first(s, op="v.inquire", event=2, m=i)["finish"]
    )
assert b["producer_observed_release"] == a["producer_observed_release"]
assert (
    first(rows, role="A", m=0)["producer_observed_release"]
    > first(s, op="m.load", m=1)["issue"]
)
first(s, op="m.arrive")["covers_through"] = 0
bad = first(track(p, s), role="A")
assert bad["notes"] and bad["producer_observed_release"] is None
first(s, op="m.load", role="B", m=2)["finish"] = None
bad = first(track(p, s), role="B")
assert (
    bad["notes"]
    and bad["last_read_complete"] is bad["producer_observed_release"] is None
)

# ReLU holds D across the in-place vector updates. E2 protects the RVM to
# RVV handoff. The fence protects RVV to DMA and E3 releases the DMA reader.
p, s, rows = trace(257, "mode=double-buffer pipeline=both", relu=True)
d = first(rows, role="D")
assert d["intermediate"]["readers"] == 128
# The first E2 only covers the first K panel.
assert (
    d["intermediate"]["ready_event_arrival"]
    == [i["event_time"] for i in s if i["op"] == "m.arrive"][1]
)
assert d["ready_event_arrival"] is None and d["ready_proof"] == "fence"
assert d["consumer_observed_ready"] == first(s, op="fence")["finish"]
assert d["release_event_arrival"] == first(s, op="dma.store")["event_time"]
assert d["producer_observed_release"] == first(s, op="m.csr", event=3)["finish"]
first(s, op="fence")["finish"] = None
bad = first(track(p, s), role="D")
assert bad["notes"] and bad["consumer_observed_ready"] is None
