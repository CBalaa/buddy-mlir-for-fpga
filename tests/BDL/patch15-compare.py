# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Score a synthetic timed 256^3 call without binutils, website data or UART."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples/BDLv1Mini/tools")
)
import gemm
import patch15_compare as compare
from device_trace import _expected


def image(folder, plan):
    # Emit a straight-line test program. The accelerator operands are
    # materialized into RV64 registers and decoded again by physical_stream.
    start = 0x80000000
    data = bytearray()
    dump = []

    def label(name):
        dump.append(f"\n{start + len(data):x} <{name}>:")

    def emit(word, text):
        dump.append(f" {start + len(data):x}: {word:08x} {text}")
        data.extend(word.to_bytes(4, "little"))

    def call(offset):
        emit(0x97, "auipc ra,0x0")
        emit(offset << 20 | 0x80E7, f"jalr {offset}(ra)")

    label("timed")
    emit(0xB0002473, "csrr s0,mcycle")
    call(12)
    emit(0xB0002573, "csrr a0,mcycle")
    label("execute")
    emit(0x0FF0000F, "fence")
    call(32)
    emit(0x0FF0000F, "fence")
    for _ in range(4):
        emit(0x02051063, f"bnez a0,{start + len(data) + 32:x}")
    emit(0x8067, "ret")
    label("bdl_program")
    for word, *operands in _expected(plan, 0xA00000):
        for value, reg, name, shift in zip(
            operands, (10, 11), ("a0", "a1"), (15, 20)
        ):
            high = (value + 2048) >> 12
            low = value - (high << 12)
            emit((high << 12) | reg << 7 | 0x37, f"lui {name},0x{high:x}")
            emit(
                (low & 4095) << 20 | reg << 15 | reg << 7 | 0x13,
                f"addi {name},{name},{low}",
            )
            word |= reg << shift
        emit(word, ".insn")
    emit(0x8067, "ret")
    (folder / "kernel.dump").write_text("\n".join(dump) + "\n")
    # Replace only the fixture fingerprint in this isolated test process.
    fixture = bytes(10 * 256**2)
    compare.PAYLOAD_SHA256 = hashlib.sha256(fixture).hexdigest()
    binary = data + bytes(0x40000 - len(data)) + fixture
    (folder / "kernel.bin").write_bytes(binary)
    return binary


proc = subprocess.run(
    [
        os.environ["BUDDY_OPT"],
        "--aref-tile-gemm",
        "--kernel-contract-annotate",
        "--convert-contract-to-aref=pipeline=both order=nm",
        "--aref-verify",
        # The archived fixture uses a grid of 64 output tiles.
        "--bdl-map=event-consumer=rvm gemm-schedule=legacy",
        "--bdl-plan-verify",
        "--bdl-emit",
        "--bdl-verify",
        "--bdl-print-plan",
        "-o",
        os.devnull,
    ],
    input=gemm.source(256, 256, 256, "nk", "separate"),
    capture_output=True,
    text=True,
    check=True,
)
reject = TestCase().assertRaisesRegex
with TemporaryDirectory() as tmp:
    folder = Path(tmp)
    path = folder / "plan.json"
    path.write_text(proc.stderr)
    plan = json.loads(proc.stderr)
    binary = image(folder, plan)
    trace = folder / "trace.json"
    score = compare.score_image(folder, trace=trace)
    assert score["offline_estimate"] and not score["board_run"]
    assert "measured_cycles" not in score and "uart_pass" not in score
    assert score["elf_sha256"] is None and score["cycles"] > 0
    assert score["bin_sha256"] == hashlib.sha256(binary).hexdigest()
    assert score["metrics"]["sync"] == score["waits"] + 2
    assert (
        sum(score["wait_cycles_by_event"].values())
        == score["metrics"]["stalls"]["event_wait"]
    )
    assert score["distance"]["count"] == 64
    replay = json.loads(trace.read_text())
    assert len(replay["buffers"]) == score["buffer_generations"] == 200
    rows = replay["instructions"]
    assert rows[0]["pc"] == 0x80000004 and rows[-1]["mnemonic"] == "ret"
    assert sum(row["op"] == "m.mma" for row in rows) == 2048
    assert sum(row["mnemonic"] == "bnez" for row in rows) == 4
    for index, message in ((0, "dump/BIN mismatch"), (-1, "website fixture")):
        binary[index] ^= 1
        (folder / "kernel.bin").write_bytes(binary)
        with reject(ValueError, message):
            compare.score_image(folder)
        binary[index] ^= 1
    (folder / "kernel.bin").write_bytes(binary)
    plan["stats"]["sync"] += 1
    path.write_text(json.dumps(plan))
    with reject(ValueError, "plan statistics"):
        compare.score_image(folder)
    next(op for op in plan["program"] if op["op"] == "rvm.mma")["reg"] ^= 1
    path.write_text(json.dumps(plan))
    with reject(ValueError, "device issue #"):
        compare.score_image(folder)
