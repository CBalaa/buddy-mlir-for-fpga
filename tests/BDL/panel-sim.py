# RUN: buddy-opt %S/panel-pipeline.mlir --aref-tile-gemm --kernel-contract-annotate --convert-contract-to-aref="pipeline=both order=nm depth=2 reuse=true" --aref-verify --bdl-map="panel-pipeline=overlap" --bdl-emit --bdl-verify --bdl-print-plan -o /dev/null 2> %t.json
# RUN: %PYTHON %s %t.json
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check queue ownership at the K512 boundary and the RVV epilogue."""

import json
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples/BDLv1Mini/tools")
)
import gemm
from physical_machine import simulate, simulate_stream
from simulator import Machine

plan = json.loads(Path(sys.argv[1]).read_text())
data = gemm.inputs(plan, 51)
ops = plan["program"]


def first(name, eid):
    return next(
        pc for pc, op in enumerate(ops) if op["op"] == name and op["id"] == eid
    )


def reject(program, reason):
    for depth in (0, 1, 3):
        try:
            Machine(dict(plan, program=program), *data, queue_limit=depth).run()
        except ValueError as exc:
            assert reason in str(exc), exc
        else:
            raise AssertionError(f"missed {reason} with depth {depth}")


# An early E4 leaves later low-half reads live even if a one-entry FIFO
# has retired all those accesses by the time the CPU observes E4.
seal = first("event.bind", 4)
read = max(
    i
    for i, op in enumerate(ops[:seal])
    if op["op"] == "rvm.load" and op["role"] == "A"
)
bad = ops.copy()
del bad[seal : seal + 2]
bad[read:read] = ops[seal : seal + 2]
reject(bad, "pending matrix read")

# Two distinct subtiles can share a descriptor. A second submission of
# the same slice, or an early observation of half a group, is illegal.
load = first("dma.load", 0)
bad = ops.copy()
bad[load + 1] = ops[load]
reject(bad, "descriptor reused")
wait = first("event.wait", 0)
bad = ops.copy()
bad[wait] = dict(ops[wait], count=2)
reject(bad, "wrong event count")

# Early vector retirement is not permission for D to leave SPM.
bind = first("event.bind", 7)
reject(ops[:bind] + ops[bind + 6 :], "before RVV completion")

# Product and C flow into RVV, whereas only the final D flows into DMA.
trace = simulate(plan)
proofs = {
    "A": {("E0", "E4"), ("E1", "E3")},
    "B": {("E0", "E4"), ("E1", "E3")},
    "P": {("E3", "E7")},
    "C": {("E5", "E7")},
    "D": {("E7", "E2")},
}
for slot in trace["buffers"]:
    assert not slot["notes"], slot
    assert (slot["ready_proof"], slot["release_proof"]) in proofs[slot["role"]]

# v.wfe can arm while an earlier vector transfer is in flight. v.arrive
# still publishes only after its own prefix has finished.
load = {"op": "v.load", "reg": 8, "addr": 0, "bytes": 256}
wait = {"op": "v.wfe", "event": 0}
arrival = {"op": "v.arrive", "event": 1}
rows = simulate_stream([load, wait, arrival], arrivals={0: [2]})["instructions"]
assert rows[1]["finish"] < rows[0]["finish"] <= rows[2]["start"]
