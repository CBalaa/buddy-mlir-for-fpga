# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Exercise the Patch18 driver with synthetic evidence, without SystemC."""

import json
import os
import subprocess
import sys
import tempfile
from argparse import Namespace
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools")
)
import aref_port_benchmark as bench
from bdl import digest, write_json

lock = {"clock_hz": 20275200}
check = {"matched": 256, "guards": True}
raises = TestCase().assertRaises


def build(path, variant):
    path.mkdir(parents=True)
    (path / "kernel.input.mlir").write_bytes(b"same input")
    (path / "kernel.c").write_text(variant)
    (path / "kernel.bin").write_text(variant)
    validation = {
        "plan": {
            "m": 16,
            "n": 16,
            "k": 32,
            "nk": False,
            "init": True,
            "inplace": True,
            "relu": False,
        },
        "seed": 42,
        "matched": 256,
        "reference": "signed i64",
        "result_sha256": "same output",
        "aref_replay": check,
        "plan_matches_emitted_program": True,
        "simulations_by_queue_limit": {"1": {}},
        "generated_c": check,
        "device": {"uart_clock_hz": lock["clock_hz"], "bin_replay": check},
        "toolchain": {"reference_sha256": "same reference"},
        "artifacts": {file.name: digest(file) for file in path.iterdir()},
    }
    write_json(path / "validation.json", validation)
    return validation


def fake_run(cmd, check):
    assert check
    image, path = Path(cmd[2]), Path(cmd[4])
    assert (
        json.loads(path.with_suffix(".command.json").read_text())["command"]
        == cmd
    )
    order.append(image.read_text())
    cycles = [101, 91, 103, 89][len(order) - 1]
    path.mkdir(parents=True)
    (path / "kernel.bin").write_bytes(image.read_bytes())
    (path / "uart.log").write_bytes(
        f"BDL BOOT\r\nBDL PASS matched=256 guards=pass cycles=0x{cycles:x}\r\n".encode()
    )
    write_json(
        path / "result.json",
        {
            "pass": True,
            "uart_program_pass": True,
            "board_run": False,
            "kernel_sha256": digest(image),
            "hardware_lock": lock,
            "matched": 256,
            "errors": [],
            "cycles": cycles,
            "elapsed_s": 500,
        },
    )


with (
    tempfile.TemporaryDirectory() as tmp,
    patch.object(bench.subprocess, "run", fake_run),
):
    root = Path(tmp)
    order = []
    args = Namespace(
        baseline=root / "a",
        candidate=root / "b",
        cases=["serial"],
        sim_root=root,
        out=root / "out",
        pairs=2,
        timeout=3600,
        max_cycles=5000000,
    )
    model = root / "patch18-fast"
    model.mkdir()
    write_json(model / "hardware-lock.json", lock)
    (root / "run_buddy.py").touch()
    (model / "sc-fast").touch()
    build(args.baseline / "serial", "A")
    candidate = args.candidate / "serial"
    validation = build(candidate, "B")
    bench.benchmark(args)
    assert order == ["A", "B", "A", "B"]
    row = json.loads((args.out / "summary.json").read_text())["cases"]["serial"]
    assert row["stable_improvement"]
    assert row["paired_delta_cycles"] == [-10, -14]
    assert row["mean_cycles"] == {"baseline": 102, "candidate": 90}
    noisy = {"baseline": [101, 111], "candidate": [99, 100]}
    assert not bench.summarize(noisy, row["kernel_sha256"])[
        "stable_improvement"
    ]
    same = {"baseline": "same", "candidate": "same"}
    assert not bench.summarize(row["cycles"], same)["stable_improvement"]
    with raises(FileExistsError):
        bench.benchmark(args)

    path = args.out / "serial" / "01-baseline"
    result = json.loads((path / "result.json").read_text())
    for key, value in (
        ("errors", ["DDR_ERROR"]),
        ("cycles", 0),
        ("cycles", 102),
        ("cycles", 101.0),
        ("cycles", "101"),
        ("cycles", True),
        ("hardware_lock", {}),
        ("matched", 255),
        ("kernel_sha256", "stale"),
    ):
        write_json(path / "result.json", {**result, key: value})
        with raises(ValueError):
            bench.read_cycles(path, lock, result["kernel_sha256"], 256)
    write_json(path / "result.json", result)
    uart = path / "uart.log"
    original_uart = uart.read_bytes()
    uart.write_bytes(original_uart + original_uart.splitlines(keepends=True)[1])
    with raises(ValueError):
        bench.read_cycles(path, lock, result["kernel_sha256"], 256)
    uart.write_bytes(original_uart.rstrip())
    with raises(ValueError):
        bench.read_cycles(path, lock, result["kernel_sha256"], 256)

    # A changed runner, model, or lock invalidates a sample while retaining
    # its complete raw evidence. No next sample may start.
    for name, artifact in (
        ("runner", root / "run_buddy.py"),
        ("model", model / "sc-fast"),
        ("lock", model / "hardware-lock.json"),
    ):
        original = artifact.read_bytes()
        order.clear()
        args.out = root / f"changed-{name}"

        def changed_run(cmd, check, name=name, artifact=artifact):
            fake_run(cmd, check)
            if name == "lock":
                write_json(artifact, {**lock, "revision": "changed"})
            else:
                artifact.write_bytes(b"changed")

        try:
            with (
                patch.object(bench.subprocess, "run", changed_run),
                raises(ValueError),
            ):
                bench.benchmark(args)
        finally:
            artifact.write_bytes(original)
        assert order == ["A"]
        sample = args.out / "serial" / "01-baseline"
        assert (sample / "result.json").is_file()
        assert (sample / "uart.log").read_bytes().endswith(b"\r\n")
        assert (sample / "kernel.bin").read_text() == "A"
        assert sample.with_suffix(".command.json").is_file()
        assert not (args.out / "summary.json").exists()
        assert not (args.out / "serial" / "02-candidate").exists()

    # Changes between samples must be rejected before the next invocation.
    order.clear()
    args.out = root / "changed-between-samples"
    read_cycles = bench.read_cycles
    artifact = model / "sc-fast"
    original = artifact.read_bytes()

    def changed_read(*values):
        cycles = read_cycles(*values)
        artifact.write_bytes(b"changed")
        return cycles

    try:
        with (
            patch.object(bench, "read_cycles", changed_read),
            raises(ValueError),
        ):
            bench.benchmark(args)
    finally:
        artifact.write_bytes(original)
    assert order == ["A"]
    assert not (args.out / "serial" / "02-candidate.command.json").exists()
    assert not (args.out / "summary.json").exists()

    # A runner error also leaves its command and raw output available.
    order.clear()
    args.out = root / "runner-failed"

    def failed_run(cmd, check):
        fake_run(cmd, check)
        raise subprocess.CalledProcessError(7, cmd)

    with (
        patch.object(bench.subprocess, "run", failed_run),
        raises(subprocess.CalledProcessError),
    ):
        bench.benchmark(args)
    assert order == ["A"]
    sample = args.out / "serial" / "01-baseline"
    assert (sample / "result.json").is_file()
    assert (sample / "uart.log").is_file()
    assert (sample / "kernel.bin").read_text() == "A"
    assert sample.with_suffix(".command.json").is_file()
    assert (args.out / "inputs.json").is_file()
    assert not (args.out / "summary.json").exists()

    args.out = root / "unused"
    bad = {**validation, "seed": 43}
    write_json(candidate / "validation.json", bad)
    with raises(ValueError):
        bench.benchmark(args)
    write_json(candidate / "validation.json", validation)
    (candidate / "kernel.bin").write_bytes(b"stale")
    with raises(ValueError):
        bench.benchmark(args)
    assert not args.out.exists()
