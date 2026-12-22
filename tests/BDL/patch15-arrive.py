# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Exercise offline arrival timing with synthetic RV64 and raw UART fixtures."""

import hashlib
import json
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples/BDLv1Mini/tools")
)
import patch15_arrive as arrive


def fixture(root, tag, *, verdict="PASS", bad_counter=False):
    edge = tag.startswith("edge")
    binary = bytearray()
    dump = ["0000 <_start>:"]
    cases, lines = [], ["BDL BOOT"]
    shapes = [(0, 4)] if edge else product((8, 24, 48), (4, 12, 24))

    def emit(word):
        dump.append(f"{len(binary):04x}: {word:08x}")
        binary.extend(word.to_bytes(4, "little"))

    for n, k in shapes:
        for variant, cycles in (("end", 350), ("middle", 350), ("fenced", 451)):
            shape = "0_reuse_diff" if edge else f"{n}_{k}"
            name = f"issue_none_{variant}_{shape}"
            idx = len(cases)
            cases.append({"name": name, "ready": 0, "delay": 12000})
            dump.append(f"{len(binary):04x} <{name}>:")
            if edge:
                for word in [
                    0x00A30637,
                    0x00A306B7,
                    0x4006869B,
                    0x00A31737,
                    0x8007071B,
                    0x00A317B7,
                    0xC007879B,
                    0x00A00837,
                    0x4008081B,
                    0x04000893,
                ]:
                    emit(word)
                before = [0xAD16042B, 0xAD1684AB, 0xAD17052B, 0xAD1785AB]
                after = [0xA918042B, 0xA91804AB, 0xA918052B, 0xA91805AB]
            else:
                emit(0x00A00637)
                emit(0x02000693)
                before = [0xA8D6002B] + [0x9410042B] * n
                after = [0xA8D6012B + (j % 6) * 128 for j in range(k)]
            emit(0xB0002F73)
            dump.append(f"{len(binary):04x} <{name}_begin>:")
            for word in before:
                emit(word)
            emit(0x13 if variant == "end" else 0x0050300B)
            emit(0x0FF0000F if variant == "fenced" else 0x13)
            for word in after:
                emit(word)
            emit(0x0050300B if variant == "end" else 0x13)
            emit(0x0FF0000F)
            dump.append(f"{len(binary):04x} <{name}_marker>:")
            emit(0x00A32023)
            emit(0xB0002573)
            for noise in (100, 0, -1):
                row = [0] * 56
                row[0], row[1], row[3] = len(lines) - 1, idx, cycles + noise
                row[-5], row[-4] = 8 if edge else k + 1, n + int(bad_counter)
                lines.append("P " + " ".join(map(str, row)))
    count = len(lines) - 1
    lines.append(
        f"X {verdict} trials={count} matched={count * 256} dma=pass rvv=pass scalar=pass guards=pass snapshots=pass"
    )
    uart = "\r\n".join(lines).encode()
    summary = {
        "seq": 1 if edge else 49955,
        "hardware": {"release": "ra-hl28-patch15"},
        "serviceStatus": "completed",
        "verdict": "PASS",
        "configMatched": True,
        "capturedBinMatched": True,
        "errors": [],
        "rows": count,
        "binSha256": hashlib.sha256(binary).hexdigest(),
        "uartSha256": hashlib.sha256(uart).hexdigest(),
    }
    files = {
        "board/summary.json": json.dumps(summary).encode(),
        "board/uart.txt": uart,
        "board/archived.bin": binary,
        "kernel.bin": binary,
        "kernel.dump": "\n".join(dump).encode(),
        "cases.json": json.dumps(cases).encode(),
    }
    (root / tag / "board").mkdir(parents=True, exist_ok=True)
    with (root / "SHA256SUMS").open("a") as sums:
        for path, data in files.items():
            (root / tag / path).write_bytes(data)
            print(
                hashlib.sha256(data).hexdigest(),
                tag + "/" + path,
                sep="  ",
                file=sums,
            )


reject = TestCase().assertRaisesRegex
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    fixture(root, "arrive2")
    fixture(root, "edge4")
    results = arrive.evaluate(root, "edge4")
    assert results["offline_estimate"]
    groups = results["groups"]
    a = groups["arrive2"]["triples"]["8_4"]
    assert a["middle_minus_end"] == {"uart": 0, "default": 0, "toggled": 64}
    assert a["fenced_minus_middle"]["uart"] == 101
    assert (
        a["fenced_minus_middle"]["default"]
        > a["fenced_minus_middle"]["toggled"]
    )
    b = groups["edge4"]["triples"]["0_reuse_diff"]
    assert b["middle_minus_end"]["toggled"] > b["middle_minus_end"]["default"]
    fixture(root, "edge5", verdict="FAIL")
    with reject(ValueError, "UART self-check"):
        arrive.evaluate(root, "edge5")
    fixture(root, "edge6", bad_counter=True)
    with reject(ValueError, "invalid final counters"):
        arrive.evaluate(root, "edge6")
    for file in ("kernel.dump", "kernel.bin", "board/uart.txt"):
        path = root / "arrive2" / file
        original = path.read_bytes()
        path.write_bytes(original + b"!")
        with reject(ValueError, "checksum mismatch"):
            arrive.evaluate(root)
        path.write_bytes(original)
