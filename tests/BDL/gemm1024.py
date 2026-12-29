# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Host-only tests for the full-size Patch18 runner and acceptance check."""

import socket
import struct
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import TestCase

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples/BDLv1Mini/tools")
)
import gemm1024 as bench
import gemm1024_report as report

raises = TestCase().assertRaises
# A and B have different tile heights and D uses the non-square C/D layout.
N = bench.N
source = np.random.default_rng(42).integers(
    -(2**30), 2**30, (N, N), dtype="<i4"
)
inputs = {
    "A": source.astype(np.int8),
    "B": (source.T + 1).astype(np.int8),
    "C": source,
    "D": -source,
}
packed = bench.encode(inputs, {"TM": 32, "TN": 64, "TK": 256})
for key, rows, cols in (
    ("A", 32, 256),
    ("B", 64, 256),
    ("C", 32, 64),
    ("D", 32, 64),
):
    expected = inputs[key]
    blocks = np.frombuffer(packed[key], expected.dtype).reshape(-1, rows, cols)
    for i, j in ((0, 1), (1, 0), (N // rows - 1, N // cols - 1)):
        np.testing.assert_array_equal(
            blocks[i * (N // cols) + j],
            expected[i * rows : (i + 1) * rows, j * cols : (j + 1) * cols],
        )

ddr = bench.image(b"", packed)
for key in ("WARM", "D"):
    begin = bench.ADDR[key] - bench.DDR
    data = ddr[begin - bench.GUARD : begin + len(packed["D"]) + bench.GUARD]
    with raises(ValueError):
        bench.verify(data, packed["D"])
    data[bench.GUARD : -bench.GUARD] = packed["D"]
    assert bench.verify(data, packed["D"])["matched"] == N * N
    for index in (0, bench.GUARD, -bench.GUARD - 1, -1):
        data[index] ^= 1
        with raises(ValueError):
            bench.verify(data, packed["D"])
        data[index] ^= 1

with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)
    control = out / "control"
    # One full 64 KiB request and a short tail, both at non-zero addresses.
    payload = packed["D"][:65544]

    def answer(server):
        for offset, count in ((0, 65536), (65536, 8)):
            conn, _ = server.accept()
            with conn:
                conn.settimeout(5)
                header = bench.receive(conn, 20)
                assert struct.unpack("<4sIQI", header) == (
                    b"H2SC",
                    1,
                    bench.ADDR["D"] + offset,
                    count,
                )
                assert bench.receive(conn, count) == bytes(count)
                conn.sendall(struct.pack("<iQ", 0, 1234))
                conn.sendall(payload[offset : offset + count])

    with (
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server,
        ThreadPoolExecutor(1) as pool,
    ):
        server.settimeout(5)
        server.bind(str(control))
        server.listen()
        pending = pool.submit(answer, server)
        assert bench.read_ddr(control, bench.ADDR["D"], len(payload)) == payload
        pending.result()

    (out / "sc.log").touch()
    (out / "sc.out").touch()
    uart = out / "uart.log"
    uart.write_bytes(b"BDL BOOT\r\nBDL DONE cycles=0x7")
    assert bench.status(out) is None
    uart.write_bytes(b"BDL BOOT\r\nBDL DONE cycles=0x7\r\n")
    assert bench.status(out) == 7
    uart.write_bytes(uart.read_bytes() * 2)
    with raises(ValueError):
        bench.status(out)
    uart.write_bytes(b"BDL BOOT\r\nBDL DONE cycles=0x7\r\n")
    (out / "sc.log").write_bytes(b"DDR_ADDRESS_ERROR\n")
    with raises(ValueError):
        bench.status(out)

samples = [
    {
        "variant": variant,
        "started": i,
        "cycles": count,
        "model_sha256": "model",
        "hardware_lock": {},
        "logical_sha256": {},
        "timer": "mcycle",
        "image_sha256": variant,
        "kernel_sha256": variant,
    }
    for i, (variant, count) in enumerate(
        zip(report.ORDER * 2, (99, 140, 103, 101, 144, 107))
    )
]
summary = report.summarize(samples)
assert summary["pass"] and summary["stable_improvement"]
assert summary["candidate_over_official"] == 1.05
samples[-1]["cycles"] += 1
assert not report.summarize(samples)["pass"]
for key in (
    "variant",
    "model_sha256",
    "image_sha256",
    "timer",
    "logical_sha256",
):
    with raises(ValueError):
        report.summarize([*samples[:-1], {**samples[-1], key: "changed"}])
with raises(ValueError):
    report.summarize(samples[:-1])
