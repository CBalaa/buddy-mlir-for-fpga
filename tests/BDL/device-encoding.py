# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Exercise the ELF checker without installing a cross toolchain."""

import sys
from pathlib import Path

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[2] / "examples" / "BDLv1Mini" / "tools"
    ),
)
from device import inspect_dump, inspect_setup, selftest_config, uart_divisor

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
WORDS = [
    0xD640002B,
    0xD606802B,
    0xD626802B,
    0xD616002B,
    *(0xA237802B + (i << 7) for i in range(8)),
    *(0xA217042B + (i << 7) for i in range(8)),
    0x0007100B,
    0x1800000B,
    0x0CB6000B,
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

SETUP = """
000000008000096e <boot_main>:
    80000ade: 3007a073 csrs mstatus,a5
    80000ae2: 80205073 csrwi 0x802,0
    80000ae6: 80305073 csrwi 0x803,0
    80000aea: 8040d073 csrwi 0x804,1
    80000e54: 00e7800b .insn 4, 0x00e7800b
    80000e58: 80005073 csrwi 0x800,0
"""
inspect_setup(SETUP, True)
for word, message in (("8040d073", "LSU"), ("00e7800b", "DMA bypass")):
    try:
        inspect_setup(SETUP.replace(word, "00000013"), True)
    except ValueError as error:
        assert message in str(error)
    else:
        raise AssertionError(f"bad initialization accepted without {word}")

assert uart_divisor(18_432_000) == 10
assert uart_divisor(20_275_200) == 11
for hz in (0, -1_843_200, 18_432_001, 65_536 * 1_843_200):
    try:
        uart_divisor(hz)
    except ValueError as error:
        assert "divisor" in str(error)
    else:
        raise AssertionError(f"accepted invalid UART clock {hz}")
