# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Plan expansion and exact scalar replay, without a vendor toolchain."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples/BDLv1Mini/tools")
)
from physical_stream import expand

BASE = 0x10000000
PLAN = {
    "m": 16,
    "n": 16,
    "k": 32,
    "tm": 16,
    "tn": 16,
    "tk": 32,
    "program": [
        {"op": "rvm.config"},
        {
            "op": "dma.load",
            "id": 0,
            "desc": 0,
            "first": False,
            "panel": 0,
            "role": "A",
            "addr": BASE + 65536,
        },
        {"op": "event.wait", "id": 0, "count": 2, "first": False},
        {"op": "event.clear", "id": 0},
        {"op": "event.ack", "id": 0},
        {"op": "event.unbind", "id": 0},
        {
            "op": "rvm.load",
            "role": "B",
            "reg": 2,
            "addr": BASE + 131072,
            "stride": 32,
        },
        {"op": "rvm.mma", "reg": 8, "lhs": 0, "rhs": 2},
        {
            "op": "rvm.store",
            "role": "D",
            "reg": 8,
            "addr": BASE + 196608,
            "stride": 64,
        },
        {"op": "rvv.relu", "addr": BASE + 196608, "count": 16},
        {"op": "rvv.fence"},
        {
            "op": "dma.store",
            "id": 3,
            "desc": 3,
            "first": False,
            "panel": 0,
            "role": "D",
            "addr": BASE + 196608,
        },
    ],
}
rows = list(expand(PLAN))
assert [r["op"] for r in rows] == (
    ["m.config"] * 20
    + ["dma.prepare"] * 4
    + ["dma.event", "dma.load"]
    + ["m.wfe", "m.clear", "m.csr", "scalar", "event.unbind"]
    + ["m.load", "m.mma", "m.store"]
    + ["v.setvl", "v.load", "v.max", "v.store"] * 2
    + ["fence"]
    + ["dma.prepare"] * 4
    + ["dma.event", "dma.store"]
)
assert [r["task"] for r in rows[19:32]] == [0] + [1] * 6 + [2, 3, 4, None, 5, 6]
assert rows[26]["count"] == 2
assert rows[32]["work"] == 8192 and rows[32]["reg"] == 8
assert [r["bytes"] for r in rows if "bytes" in r] == [
    512,
    512,
    1024,
    32,
    32,
    32,
    32,
    1024,
]
assert [r["addr"] for r in rows if r["op"] == "v.store"] == [
    BASE + 196608,
    BASE + 196640,
]
assert sum(r["work"] for r in rows if r["op"] == "v.max") == 16

# Use two iterations and Patch15 engine addresses. A wrong second iteration
# must be rejected before even the first scalar instruction reaches timing.
DUMP = """
0000000080001000 <bdl_program>:
 1000: 00a10537 lui a0,0xa10
 1004: 02000293 li t0,32
 1008: 4589 li a1,2
 100a: a855002b .insn
 100e: 15fd addi a1,a1,-1
 1010: fded bnez a1,100a <bdl_program+0xa>
 1012: 8082 ret
"""
loop = dict(
    PLAN,
    m=32,
    program=[
        {
            "op": "rvm.load",
            "role": "A",
            "reg": 0,
            "id": 0,
            "stride": 32,
            "addr": BASE + 65536,
        }
    ],
)


def check(plan, text):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "kernel.dump"
        path.write_text(text)
        return list(expand(plan, path, spm_base=0xA00000))


path = check(loop, DUMP)
assert len(path) == 10
assert [r["taken"] for r in path if r["op"] == "branch"] == [True, False, True]
assert [r["pc"] for r in path if r["compressed"]] == [
    0x1008,
    0x100E,
    0x1010,
    0x100E,
    0x1010,
    0x1012,
]
assert path[5]["target"] == 0x100A and path[5]["src"] == ["a1"]
for task, idx in enumerate([3, 6]):
    load = path[idx]
    assert load["task"] == load["m"] == task and load["pc"] == 0x100A
    assert load["plan_pc"] == 0 and load["addr"] == BASE + 65536
    assert load["src"] == ["a0", "t0"]
assert path[-1]["task"] is None and path[-1]["mnemonic"] == "ret"

with TemporaryDirectory() as tmp:
    dump = Path(tmp) / "kernel.dump"
    dump.write_text(DUMP.replace("4589 li a1,2", "4585 li a1,1"))
    try:
        next(expand(loop, dump, spm_base=0xA00000))
    except ValueError as error:
        assert "issue #2" in str(error)
    else:
        raise AssertionError("partially verified trace accepted")

# RVV Event control uses the compressed shift of the same scalar that
# receives v.inquire. Acceleration register numbers do not alias GPRs.
ack = dict(
    PLAN,
    event_consumer="rvv",
    program=[{"op": "event.ack", "id": 3}, {"op": "event.unbind", "id": 3}],
)
control = check(
    ack,
    """
0000000080001000 <bdl_program>:
 1000: 0030260b .insn
 1004: 8215 srli a2,a2,0x5
 1006: 0306100b .insn
 100a: 8082 ret
""",
)
for trace in (control[:-1], list(expand(ack))):
    query, shift, unbind = trace
    assert query["op"] == "v.inquire" and query["event"] == 3
    assert shift["op"] == "scalar" and shift["mnemonic"] == "srli"
    assert shift["src"] == [query["dst"]] == [shift["dst"]] == unbind["src"]
