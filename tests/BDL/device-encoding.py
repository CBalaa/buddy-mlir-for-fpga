# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Exercise the ELF checker without installing a cross toolchain."""

import sys
from pathlib import Path
from unittest import TestCase

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[2] / "examples" / "BDLv1Mini" / "tools"
    ),
)
from device import (
    inspect_dump,
    inspect_kernel_setup,
    inspect_setup,
    selftest_config,
    uart_divisor,
)

KERNEL = """
#define BDL_M 16
#define BDL_N 16
#define BDL_K 32
#define BDL_TM 16
#define BDL_TN 16
#define BDL_TK 32
#define BDL_NK 1
#define BDL_INIT 1
#define BDL_INPLACE 1
#define BDL_RELU 1
bdl_config();
bdl_bind(0);
bdl_dma_a(0, 0, 268500992, m, 0);
bdl_wait(0, 1);
bdl_clear(0);
bdl_ack(0);
bdl_unbind(0);
bdl_mload_a(0, 268500992, 32);
bdl_mload_b(4, 268501504, 32);
bdl_mload_c(8, 268435456, 64);
bdl_mma(8, 0, 4);
bdl_mstore(8, 268632064, 64);
bdl_m_arrive(2);
bdl_relu(268632064, 256);
bdl_fence();
"""

large = KERNEL.replace("BDL_K 32", "BDL_K 2147483647")
for dim in ("M", "N"):
    assert (
        selftest_config(large.replace(f"BDL_{dim} 16", f"BDL_{dim} 0"))[dim]
        == 0
    )
try:
    selftest_config(large)
except ValueError as error:
    assert "254 MiB" in str(error)
else:
    raise AssertionError("nonempty inputs must still fit in DDR")

# An excerpt with each kind of static issue site. The plan verifier checks
# dynamic dependencies separately.
PROLOGUE = [
    0xD640002B,
    0xD606802B,
    0xD626802B,
    0xD616002B,
    *(0xA237802B + (i << 7) for i in range(8)),
    *(0xA217042B + (i << 7) for i in range(8)),
    0x0007100B,
    0x1800000B,
    0x0CB6000B,
]
WORDS = [
    *PROLOGUE,
    0x0025B00B,
    0x0030300B,
    0x81102073,
    0x00000F93,
    0x000F900B,
    0xA8B8802B,
    0xA8B60A2B,
    0xA905842B,
    0x9440042B,
    0xAD06042B,
    0x0090300B,
]
DUMP = (
    "0000000080000234 <bdl_program>:\n"
    + "".join(f"  {4 * i:x}: {w:08x} .insn\n" for i, w in enumerate(WORDS))
    + """  100: 0d07f6d7 vsetvli a3,a5,e32,m1,ta,ma
  104: 02076407 vle32.v v8,(a4)
  108: 1e804457 vmax.vx v8,v8,zero
  10c: 02076427 vse32.v v8,(a4)
  110: 0ff0000f fence
"""
)
assert inspect_dump(DUMP, KERNEL)["mma"] == 1
for before, after, reason in (
    ("9440042b", "9440002b", "unexpected Ztt"),  # Acc index below 8
    ("9440042b", "9450042b", "operand mismatch"),  # valid but wrong RHS
    ("a8b60a2b", "a8b6022b", "load_b"),  # B role bit unset
    ("1800000b", "1810000b", "operand mismatch"),  # wrong event
    ("0cb6000b", "00000013", "not paired"),  # lost launch
    ("000f900b", "0000100b", "Event control"),
    ("00000f93", "00000013", "unbind"),
    ("81102073", "00000013", "ack"),
    ("vse32.v", "vs1r.v", "vector spill"),
    ("e32,m1", "e32,m8", "e32, m1"),
    ("02076427", "020764a7", "machine operands"),  # store v9
    ("02076427", "0206e427", "machine operands"),  # wrong store base
):
    try:
        inspect_dump(DUMP.replace(before, after), KERNEL)
    except ValueError as error:
        assert reason in str(error), error
    else:
        raise AssertionError(f"accepted {before} -> {after}")

# The overlap program replaces the C seed by an overwriting multiply and
# adds C in RVV. Keep a single four-row chunk and its completion handshake.
PANEL = """
#define BDL_M 64
#define BDL_N 64
#define BDL_K 1024
#define BDL_TM 32
#define BDL_TN 64
#define BDL_TK 256
#define BDL_NK 1
#define BDL_INIT 1
#define BDL_INPLACE 0
#define BDL_RELU 0
#define BDL_PANEL_PIPELINE 1
#define BDL_RVV_EVENTS 1
bdl_config();
bdl_bind(0);
bdl_dma_a(0, 0, 268533760, m, 0);
bdl_wait(0, 1);
bdl_clear(0);
bdl_ack(0);
bdl_unbind(0);
bdl_mload_a(0, 268533760, 256);
bdl_mload_b(4, 268500992, 256);
bdl_mul(8, 0, 4);
bdl_mma(8, 0, 4);
bdl_mstore(8, 268566528, 256);
bdl_m_arrive(2);
bdl_v_add(268632064, 268566528, 268574720, 256);
bdl_bind(7);
bdl_v_arrive(7);
"""
PANEL_WORDS = [
    *PROLOGUE,
    0x0805A00B,  # v.wfe 0
    0x0C00200B,
    0x0000260B,
    0x00565613,
    0x0006100B,
    0xA8B8802B,
    0xA8B60A2B,
    0xD840042B,
    0x9440042B,
    0xAD06042B,
    0x0090300B,
]
PANEL_DUMP = (
    "0000000080000234 <bdl_program>:\n"
    + "".join(
        f"  {4 * i:x}: {w:08x} .insn\n" for i, w in enumerate(PANEL_WORDS)
    )
    + "  100: 0d367057 vsetvli zero,a2,e32,m8,ta,ma\n"
    + "".join(
        f"  {0x104 + 4 * i:x}: {word}\n"
        for i, word in enumerate(
            [
                "02076407 vle32.v",
                "0206e807 vle32.v",
                "02880457 vadd.vv",
                "0207e427 vse32.v",
            ]
            * 4
        )
    )
    + """  144: 0707900b .insn
  148: 0070200b .insn
  14c: 0470200b .insn
"""
)
assert inspect_dump(PANEL_DUMP, PANEL)["vadd.vv"] == 4
for before, after, reason in (
    ("d840042b", "9440042b", "mul"),  # accumulating into an old Acc
    ("0d367057", "0d067057", "RVV add"),  # m1 instead of m8
    ("0206e807", "0206e407", "RVV add"),  # C clobbers the product
    ("02880457", "02840457", "RVV add"),  # both sources are v8
    ("0207e427", "0207e827", "RVV add"),  # store C instead of D
    ("0070200b", "0060200b", "matching v.inquire"),
    ("0070200b", "00000013", "matching v.inquire"),
    ("0470200b", "0470a00b", "matching v.inquire"),
):
    try:
        inspect_dump(PANEL_DUMP.replace(before, after), PANEL)
    except ValueError as error:
        assert reason in str(error), error
    else:
        raise AssertionError(f"accepted {before} -> {after}")

SETUP = """
000000008000096e <boot_main>:
    80000ade: 3007a073 csrs mstatus,a5
    80000ae2: 80205073 csrwi 0x802,0
    80000ae6: 80305073 csrwi 0x803,0
    80000aea: 8040d073 csrwi 0x804,1
    80000e54: 00e7800b .insn 4, 0x00e7800b
    80000e58: 80005073 csrwi 0x800,0
"""
assert inspect_setup(SETUP, True) == 1
for word, message in (("8040d073", "LSU"), ("00e7800b", "DMA bypass")):
    try:
        inspect_setup(SETUP.replace(word, "00000013"), True)
    except ValueError as error:
        assert message in str(error)
    else:
        raise AssertionError(f"bad initialization accepted without {word}")

raises = TestCase().assertRaisesRegex
EARLY = SETUP.replace("8040d073", "80405073")
PLAN = {"panel_pipeline": "overlap", "event_consumer": "rvv"}
RVV_ONLY = PANEL.replace("#define BDL_PANEL_PIPELINE 1\n", "")
for kernel, plan, expected, correct, wrong in (
    (PANEL, PLAN, 0, EARLY, SETUP),
    (RVV_ONLY, {"event_consumer": "rvv"}, 1, SETUP, EARLY),
    (KERNEL, {}, 1, SETUP, EARLY),
):
    cfg = selftest_config(kernel)
    # CSRRS with rs1=x0 reads the mode and does not overwrite it.
    read = "    80000e5c: 80402573 csrr a0,0x804\n"
    assert inspect_kernel_setup(correct + read, kernel, cfg, plan) == expected
    missing = correct.replace("80405073", "00000013").replace(
        "8040d073", "00000013"
    )
    for invalid in (wrong, missing, correct.replace("80305073", "00000013")):
        with raises(ValueError, "LSU"):
            inspect_kernel_setup(invalid, kernel, cfg, plan)
    for word in ("80405073", "8040d073", "80401073", "8040a073", "8040f073"):
        with raises(ValueError, "LSU"):
            inspect_kernel_setup(
                correct + f"    80000e5c: {word} .insn\n", kernel, cfg, plan
            )

with raises(ValueError, "panel pipeline"):
    inspect_kernel_setup(SETUP, RVV_ONLY, selftest_config(RVV_ONLY), PLAN)
with raises(ValueError, "panel pipeline"):
    inspect_kernel_setup(
        EARLY, PANEL, selftest_config(PANEL), {"event_consumer": "rvv"}
    )
with raises(ValueError, "without ReLU"):
    inspect_kernel_setup(EARLY, PANEL, selftest_config(KERNEL), PLAN)
with raises(ValueError, "RVV events"):
    inspect_kernel_setup(
        EARLY,
        PANEL.replace("RVV_EVENTS 1", "RVV_EVENTS 0"),
        selftest_config(PANEL),
        PLAN,
    )
assert inspect_setup(SETUP.replace("8040d073", "00000013"), False) is None
with raises(ValueError, "unexpected RVV"):
    inspect_setup(EARLY, False)

assert uart_divisor(18_432_000) == 10
assert uart_divisor(20_275_200) == 11
for hz in (0, -1_843_200, 18_432_001, 65_536 * 1_843_200):
    try:
        uart_divisor(hz)
    except ValueError as error:
        assert "divisor" in str(error)
    else:
        raise AssertionError(f"accepted invalid UART clock {hz}")
