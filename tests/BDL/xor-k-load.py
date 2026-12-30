# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check static K-load address dependencies without a target toolchain."""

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
    _expected_sites,
    inspect_xor_k_loads,
    verify_xor_k_chain,
)


def xori(destination=14, mask=11, immediate=32):
    return (
        (immediate << 20) | (mask << 15) | (4 << 12) | (destination << 7) | 0x13
    )


def add(destination=14, left=14, base=10):
    return (base << 20) | (left << 15) | (destination << 7) | 0x33


def compressed_add(destination=14, base=10):
    return 0x9002 | (destination << 7) | (base << 2)


def load(matrix=0, address=14, stride=15):
    return 0xA800002B | (stride << 20) | (address << 15) | (matrix << 7)


VALID = (xori(), add(), load())
KERNEL = "bdl_mload_a_k(0, baseA + 4096, k_flip, 32, 256);\n"
CHECK = TestCase()


def disassembly(words=VALID, *, gap=0):
    text = "0000000080000000 <bdl_program>:\n"
    pc = 0x80000000
    for index, word in enumerate(words):
        if index == 1:
            pc += gap
        width = 4 if word & 3 == 3 else 2
        text += f"  {pc:x}: {word:0{2 * width}x} .insn\n"
        pc += width
    return text


# Test the two immediate boundaries, both ADD encodings and both roles.
for immediate in (0, 2047):
    for addition in (add(), compressed_add()):
        for role, matrix, register in (("a", 0, 0), ("b", 18, 2)):
            chain = (xori(immediate=immediate), addition, load(matrix=matrix))
            assert verify_xor_k_chain(*chain) == (role, register, immediate)
            source = (
                f"bdl_mload_{role}_k({register}, base, mask, "
                f"{immediate}, 256);\n"
            )
            assert inspect_xor_k_loads(disassembly(chain), source) == 1


for label, chain, diagnostic in (
    ("wrong XOR opcode", (VALID[0] ^ 0x1000, *VALID[1:]), "xori"),
    ("negative XOR immediate", (xori(immediate=2048), *VALID[1:]), "xori"),
    ("mask/output alias", (xori(mask=14), *VALID[1:]), "aliases"),
    ("base/output alias", (VALID[0], add(base=14), VALID[2]), "aliases"),
    ("stride/output alias", (*VALID[:2], load(stride=14)), "aliases"),
    ("wrong ADD source", (VALID[0], add(left=13), VALID[2]), "dependency"),
    (
        "wrong ADD destination",
        (VALID[0], add(destination=13), VALID[2]),
        "dependency",
    ),
    ("wrong load address", (*VALID[:2], load(address=13)), "dependency"),
    ("C register role", (*VALID[:2], load(matrix=8)), "aliases"),
    ("store replaces load", (*VALID[:2], VALID[2] ^ (1 << 26)), "matrix load"),
    (
        "compressed zero base",
        (VALID[0], compressed_add(base=0), VALID[2]),
        "aliases",
    ),
):
    with (
        CHECK.subTest(case=label),
        CHECK.assertRaisesRegex(ValueError, diagnostic),
    ):
        verify_xor_k_chain(*chain)


for label, dump, source, diagnostic in (
    ("missing XOR", disassembly((0x13, *VALID[1:])), KERNEL, "missing xori"),
    (
        "missing ADD",
        disassembly((VALID[0], 0x13, VALID[2])),
        KERNEL,
        "dependent add",
    ),
    ("noncontiguous PCs", disassembly(gap=2), KERNEL, "noncontiguous"),
    (
        "wrong source offset",
        disassembly(),
        KERNEL.replace("32, 256", "64, 256"),
        "differs from HAL",
    ),
    (
        "wrong source register",
        disassembly(),
        KERNEL.replace("_k(0,", "_k(1,"),
        "differs from HAL",
    ),
    (
        "wrong source role",
        disassembly(),
        KERNEL.replace("mload_a_k", "mload_b_k"),
        "differs from HAL",
    ),
    (
        "missing required site",
        disassembly(),
        KERNEL + "bdl_mload_b_k(2, baseB, k_flip, 64, 256);\n",
        "missing K load address sites",
    ),
    (
        "source offset outside range",
        disassembly(),
        KERNEL.replace("32, 256", "2048, 256"),
        "invalid K load HAL",
    ),
    (
        "source offset is not literal",
        disassembly(),
        KERNEL.replace("32, 256", "offset, 256"),
        "unrecognized K load HAL",
    ),
):
    with (
        CHECK.subTest(case=label),
        CHECK.assertRaisesRegex(ValueError, diagnostic),
    ):
        inspect_xor_k_loads(dump, source)


# Legacy HAL sites remain valid beside K loads. Duplicated compiler sites
# must each retain their dependency, and cannot replace another required site.
plain = "bdl_mload_a(1, baseA + 224, 256);\n"
mixed = disassembly((*VALID, load(matrix=1)))
assert inspect_xor_k_loads(mixed, KERNEL + plain) == 1
assert inspect_xor_k_loads(disassembly((load(matrix=1),)), plain) == 0
assert inspect_xor_k_loads(disassembly(VALID * 2), KERNEL) == 2
assert _expected_sites(KERNEL + plain) == {("load_a", 0), ("load_a", 1)}
assert _expected_sites("bdl_mload_b_k(2, baseB, mask, 0, 256);\n") == {
    ("load_b", 2)
}

# A four-panel load uses the aligned row XORed with the direction bit
# mask. Only the immediate XOR remains adjacent to the matrix load.
for tk in (64, 128, 256):
    definitions = (
        "#define BDL_PANEL_PIPELINE 1\n"
        f"#define BDL_TK {tk}\n#define BDL_K {4 * tk}\n"
    )
    for role, matrix, register in (("a", 0, 0), ("b", 18, 2)):
        for offset in range(0, tk, 32):
            source = definitions + (
                f"bdl_mload_{role}_k({register}, base, mask, {offset}, {tk});\n"
            )
            pair = (xori(immediate=offset), load(matrix=matrix))
            assert inspect_xor_k_loads(disassembly(pair), source) == 1
            with CHECK.assertRaisesRegex(ValueError, "noncontiguous"):
                inspect_xor_k_loads(disassembly(pair, gap=2), source)
            for base in (0xA00000, 0x10000000):
                for mask in (0, tk - 32):
                    assert (base ^ mask ^ offset) == base + (mask ^ offset)

with CHECK.assertRaisesRegex(ValueError, "dependency"):
    inspect_xor_k_loads(
        disassembly((xori(), load(address=13))), definitions + KERNEL
    )
with CHECK.assertRaisesRegex(ValueError, "missing"):
    inspect_xor_k_loads(disassembly((xori(), load())), KERNEL)
