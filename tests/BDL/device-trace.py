# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check resolved operands and control flow with a small RV64 issue loop."""

import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples/BDLv1Mini/tools")
)
from device_trace import _execute, verify_trace

# Two iterations over M. Both visit the same static issue sites. Only
# replaying the backedge can detect the wrong row coordinate on iteration 2.
TRACE = """
 1010c: 10010537 lui a0,0x10010
 10110: 001005b7 lui a1,0x100
 10114: 0205859b addiw a1,a1,32
 10118: 6605 lui a2,0x1
 1011a: 2611 addiw a2,a2,4
 1011c: 4681 li a3,0
 1011e: 4705 li a4,1
 10120: 4789 li a5,2
 10122: 02000293 li t0,32
 10126: 0065000b .insn 4,0x0065000b
 1012a: 0035800b .insn 4,0x0035800b
 1012e: 01469313 slli t1,a3,0x14
 10132: 0083000b .insn 4,0x0083000b
 10136: 0090000b .insn 4,0x0090000b
 1013a: 1800000b .insn 4,0x1800000b
 1013e: 0cb6000b .insn 4,0x0cb6000b
 10142: 0027300b .insn 4,0x0027300b
 10146: a855002b .insn 4,0xa855002b
 1014a: 0685 addi a3,a3,1
 1014c: fcf69de3 bne a3,a5,10126 <bdl_program+0x1a>
 10150: 8082 ret
"""
PLAN = {
    "m": 32,
    "n": 16,
    "k": 32,
    "tm": 16,
    "tn": 16,
    "tk": 32,
    "program": [
        {
            "op": "dma.load",
            "id": 0,
            "first": False,
            "desc": 0,
            "panel": 0,
            "addr": 0x10010000,
        },
        {"op": "event.wait", "id": 0, "first": False, "count": 1},
        {
            "op": "rvm.load",
            "id": 0,
            "reg": 0,
            "role": "A",
            "addr": 0x10010000,
            "stride": 32,
        },
    ],
}
assert verify_trace(TRACE, PLAN) == 16

# First iteration prefetches C for tile 1. The wait in tile 1 accounts
# for a resident A, which is loaded only at the start of the MN stripe.
CROSS = dict(
    PLAN,
    m=16,
    n=32,
    order="mn",
    pipeline="both",
    resident=True,
    banks="split",
    target={"engine_base": 0x10000000, "bank_bytes": 65536},
    program=[
        {"op": "event.wait", "id": 0, "first": True, "count": 2},
        {"op": "tile.begin", "delta": 1},
        {
            "op": "rvm.load",
            "id": 0,
            "reg": 8,
            "role": "C",
            "addr": 0x10000000,
            "stride": 64,
        },
        {"op": "tile.end"},
    ],
)
PREFETCH = """
 1000: 4681 li a3,0
 1002: 0016b713 seqz a4,a3
 1006: 0705 addi a4,a4,1
 1008: 0027300b .insn 4,0x0027300b
 100c: 10000537 lui a0,0x10000
 1010: 40050513 addi a0,a0,1024
 1014: 04000293 li t0,64
 1018: a855042b .insn 4,0xa855042b
 101c: 0685 addi a3,a3,1
 101e: 0016b713 seqz a4,a3
 1022: 0705 addi a4,a4,1
 1024: 0027300b .insn 4,0x0027300b
 1028: 8082 ret
"""
assert verify_trace(PREFETCH, CROSS) == 3
try:
    verify_trace(
        PREFETCH.replace("40050513 addi a0,a0,1024", "00050513 mv a0,a0"), CROSS
    )
except ValueError as error:
    assert "issue #2 " in str(error), error
else:
    raise AssertionError("stale C slot accepted")

local = TRACE.replace("10010537 lui a0,0x10010", "00a10537 lui a0,0xa10")
assert verify_trace(local, PLAN, spm_base=0xA00000) == 16
try:
    verify_trace(TRACE, PLAN, spm_base=0xA00000)
except ValueError as error:
    assert "issue #1 " in str(error), error
else:
    raise AssertionError("stale engine address accepted")
for before, after, position in (
    ("10010537 lui a0,0x10010", "10020537 lui a0,0x10020", 1),
    ("0205859b addiw a1,a1,32", "0405859b addiw a1,a1,64", 2),
    ("2611 addiw a2,a2,4", "2651 addiw a2,a2,20", 6),
    ("4705 li a4,1", "4709 li a4,2", 7),
    ("02000293 li t0,32", "04000293 li t0,64", 8),
    ("4789 li a5,2", "4785 li a5,1", 9),
    ("01469313 slli t1,a3,0x14", "01569313 slli t1,a3,0x15", 11),
    ("4789 li a5,2", "478d li a5,3", 17),
):
    try:
        verify_trace(TRACE.replace(before, after), PLAN)
    except ValueError as error:
        assert f"issue #{position} " in str(error), error
    else:
        raise AssertionError(f"accepted {before} -> {after}")

# Unknown scalar mnemonics must not silently execute as their common prefix.
for body, program, message in (
    (
        TRACE.replace("01469313 slli t1,a3,0x14", "02a69333 mulh t1,a3,a0"),
        PLAN["program"],
        "unsupported scalar instruction mulh",
    ),
    ("", PLAN["program"], "empty disassembly"),
    (TRACE, [{"op": "repeat.end"}], "invalid BDL repeat.end"),
    (TRACE, [{"op": "repeat.begin", "count": 0}], "invalid BDL repeat.begin"),
    (TRACE, [{"op": "repeat.begin", "count": 1}], "unterminated BDL"),
):
    try:
        verify_trace(body, dict(PLAN, program=program))
    except ValueError as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"expected {message}")

# A vector event acknowledgement must return to a GPR and feed the next
# two instructions, even when a different GPR already contains zero.
EVENTS = dict(
    PLAN,
    m=16,
    event_consumer="rvv",
    program=[
        {"op": "event.bind", "id": 3},
        {"op": "rvm.arrive", "id": 3},
        {"op": "event.wait", "id": 3, "first": False, "count": 1},
        {"op": "event.clear", "id": 3},
        {"op": "event.ack", "id": 3},
        {"op": "event.unbind", "id": 3},
    ],
)
VECTOR = """
 1000: 6511 lui a0,0x4
 1002: 0541 addi a0,a0,16
 1004: 4585 li a1,1
 1006: 4681 li a3,0
 1008: 0305100b .insn
 100c: 00d0300b .insn
 1010: 0835a00b .insn
 1014: 0c30200b .insn
 1018: 0030260b .insn
 101c: 00565613 srli a2,a2,0x5
 1020: 0306100b .insn
 1024: 8082 ret
"""
assert verify_trace(VECTOR, EVENTS) == 6
compressed = (
    VECTOR.replace("00565613", "8215")
    .replace("1020:", "101e:")
    .replace("1024:", "1022:")
)
assert verify_trace(compressed, EVENTS) == 6
for old, bad in (
    ("0541 addi a0,a0,16", "0505 addi a0,a0,1"),
    ("0835a00b", "00e5b00b"),  # RVM wait
    ("0c30200b", "0c20200b"),  # wrong event
    ("0030260b", "0030200b"),  # discarded query
    ("0030260b", "0030a60b"),  # nonzero rs1
    ("00565613", "00665613"),  # wrong shift still yields zero
    ("00565613", "0056d613"),  # shift a different register
    ("0306100b", "0306900b"),  # known zero without a dependency
    ("0306100b", "0206100b"),  # wrong unbind ID
):
    try:
        verify_trace(VECTOR.replace(old, bad), EVENTS)
    except ValueError:
        pass
    else:
        raise AssertionError(f"accepted invalid RVV event {bad}")

# A successor E0 wait uses its destination row. At the stripe boundary
# both K256 B subtiles must be fetched again. A final E7 arrival must query
# its own event even if an earlier wait already returned a master ID.
PANEL = dict(
    CROSS,
    m=64,
    n=128,
    k=1024,
    tm=32,
    tn=64,
    tk=256,
    order="nm",
    mode="double-buffer",
    panel_pipeline="overlap",
    event_consumer="rvv",
    nk=True,
    init=True,
    inplace=False,
    relu=False,
    resources={"spm": []},
    program=[
        {"op": "tile.begin", "delta": 1},
        {"op": "event.wait", "id": 0, "first": True, "count": 4},
        {"op": "tile.end"},
        {"op": "tile.begin", "delta": 2},
        {"op": "rvv.arrive", "id": 7},
        {"op": "tile.end"},
    ],
)
SUCCESSORS = """
 1000: 4509 li a0,2
 1002: 4591 li a1,4
 1004: 0805200b .insn
 1008: 0805a00b .insn
 100c: 0805200b .insn
 1010: 0070200b .insn
 1014: 0470200b .insn
 1018: 8082 ret
"""
assert verify_trace(SUCCESSORS, PANEL) == 5
for old, bad in (
    ("4509 li a0,2", "450d li a0,3"),  # only one resident B subtracted
    ("0805a00b", "0805200b"),  # stale B at the start of the next stripe
    ("0070200b", "0060200b"),  # wrong query
    ("0470200b", "0460200b"),  # wrong arrival
):
    try:
        verify_trace(SUCCESSORS.replace(old, bad), PANEL)
    except ValueError:
        pass
    else:
        raise AssertionError(f"accepted invalid panel issue {bad}")

# The delayed E3 guard can compile to a range comparison. Include a negative
# signed operand to distinguish unsigned branches when replaying the ELF.
for op, word, taken in (
    ("bgeu", "00b57463", True),
    ("bltu", "00b56463", False),
    ("bge", "00b55463", False),
    ("blt", "00b54463", True),
):
    body = f"""
    1000: fff00513 li a0,-1
    1004: 00100593 li a1,1
    1008: {word} {op} a0,a1,1010
    100c: 00d0300b .insn
    1010: 8082 ret
    """
    assert len(list(_execute(body))) == int(not taken)

# With fixed slice, the coordinate is initialized once outside the loop.
fixed = TRACE.replace(
    " 10136: 0090000b .insn 4,0x0090000b", " 10136: 00000013 nop"
)
fixed = " 10108: 0090000b .insn 4,0x0090000b\n" + fixed
assert verify_trace(fixed, dict(PLAN, hoist_zero_slice=True)) == 15
try:
    verify_trace(TRACE, dict(PLAN, hoist_zero_slice=True))
except ValueError as error:
    assert "device issue" in str(error)
else:
    raise AssertionError("missing slice initialization was accepted")
