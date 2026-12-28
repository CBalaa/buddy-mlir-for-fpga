#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Alternate validated bdl.py images on Patch18 SystemC and compare UART mcycle."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean

import bdl
import compare

VARIANTS = ("baseline", "candidate")
UART_PASS = re.compile(
    rb"(?m)^BDL PASS matched=(\d+) guards=pass cycles=0x([0-9a-fA-F]+)\r?\n"
)


def preflight(roots, case, lock):
    """Reject stale images or different workloads before starting SystemC."""
    images = {}
    common = None
    for variant, root in roots.items():
        path = root / case
        validation = json.loads((path / "validation.json").read_text())
        info = compare.identity(validation)
        info["reference_sha256"] = validation["toolchain"]["reference_sha256"]
        if common is None:
            common = info
        elif common != info:
            raise ValueError(f"{path}: workload or expected result differs")
        for name in ("kernel.input.mlir", "kernel.c", "kernel.bin"):
            if bdl.digest(path / name) != validation["artifacts"][name]:
                raise ValueError(f"{path}: stale {name}")
        device = validation["device"]
        if device["uart_clock_hz"] != lock["clock_hz"]:
            raise ValueError(f"{path}: UART clock differs from hardware lock")
        for check in (validation["generated_c"], device["bin_replay"]):
            if (
                check["matched"] != info["matched"]
                or check["guards"] is not True
            ):
                raise ValueError(f"{path}: incomplete C or BIN replay")
        images[variant] = validation["artifacts"]["kernel.bin"]
    return {"workload": common, "kernel_sha256": images}


def read_cycles(path, lock, image_sha256, matched):
    result = json.loads((path / "result.json").read_text())
    cycles = result["cycles"]
    if (
        result["pass"] is not True
        or result["uart_program_pass"] is not True
        or result["errors"] != []
        or result["board_run"] is not False
        or result["hardware_lock"] != lock
        or result["kernel_sha256"] != image_sha256
        or bdl.digest(path / "kernel.bin") != image_sha256
        or result["matched"] != matched
        or type(cycles) is not int
        or cycles <= 0
    ):
        raise ValueError(f"{path}: invalid SystemC result")
    uart = (path / "uart.log").read_bytes()
    passes = UART_PASS.findall(uart)
    if (
        b"BDL BOOT" not in uart.splitlines()
        or len(passes) != 1
        or int(passes[0][0]) != matched
        or int(passes[0][1], 16) != cycles
    ):
        raise ValueError(f"{path}: UART disagrees with result.json")
    return cycles


def summarize(cycles, images):
    a, b = (cycles[key] for key in VARIANTS)
    spread = {key: max(seq) - min(seq) for key, seq in cycles.items()}
    # A re-run of identical code is a control, even if the timings differ.
    changed = images["baseline"] != images["candidate"]
    return {
        "cycles": cycles,
        "spread_cycles": spread,
        "mean_cycles": {key: mean(seq) for key, seq in cycles.items()},
        "paired_delta_cycles": [y - x for x, y in zip(a, b)],
        "mean_delta_percent": (mean(b) - mean(a)) * 100 / mean(a),
        "image_changed": changed,
        "stable_improvement": changed
        and max(b) < min(a)
        and mean(a) - mean(b) > max(spread.values()),
    }


def simulator_identity(root):
    model = root / "patch18-fast"
    return {
        "hardware_lock": json.loads((model / "hardware-lock.json").read_text()),
        "runner_sha256": bdl.digest(root / "run_buddy.py"),
        "model_sha256": bdl.digest(model / "sc-fast"),
    }


def verify_simulator(root, expected):
    if simulator_identity(root) != expected:
        raise ValueError(
            f"{root}: simulator artifacts changed during benchmark"
        )


def benchmark(args):
    roots = {key: getattr(args, key) for key in VARIANTS}
    runner = args.sim_root / "run_buddy.py"
    identity = simulator_identity(args.sim_root)
    lock = identity["hardware_lock"]
    cases = {name: preflight(roots, name, lock) for name in args.cases}
    report = {
        "board_run": False,
        "SC_HOST_CPUS": os.getenv("SC_HOST_CPUS"),
        **identity,
        "cases": cases,
    }
    args.out.mkdir(parents=True, exist_ok=False)
    bdl.write_json(args.out / "inputs.json", report)
    for name, case in cases.items():
        cycles = {key: [] for key in VARIANTS}
        (args.out / name).mkdir()
        for i, variant in enumerate(VARIANTS * args.pairs, 1):
            verify_simulator(args.sim_root, identity)
            path = args.out / name / f"{i:02d}-{variant}"
            command = [
                sys.executable,
                str(runner),
                str(roots[variant] / name / "kernel.bin"),
                "--out",
                str(path),
                "--timeout",
                str(args.timeout),
                "--max-cycles",
                str(args.max_cycles),
            ]
            bdl.write_json(
                path.with_suffix(".command.json"), {"command": command}
            )
            try:
                subprocess.run(command, check=True)
            finally:
                verify_simulator(args.sim_root, identity)
            sample = read_cycles(
                path,
                lock,
                case["kernel_sha256"][variant],
                case["workload"]["matched"],
            )
            cycles[variant].append(sample)
        case.update(summarize(cycles, case["kernel_sha256"]))
        print(
            f"{name} {cycles} delta={case['mean_delta_percent']:+.2f}%",
            flush=True,
        )
    bdl.write_json(args.out / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--sim-root", type=Path, required=True)
    parser.add_argument(
        "--cases", nargs="+", default=["serial", "relu", "multi", "reuse"]
    )
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument(
        "--timeout", type=int, default=14400, help="host seconds per run"
    )
    parser.add_argument("--max-cycles", type=int, default=15_000_000)
    parser.add_argument("-o", "--out", type=Path, required=True)
    args = parser.parse_args()
    if args.pairs < 2:
        parser.error("at least two pairs are required")
    if len(set(args.cases)) != len(args.cases) or any(
        Path(name).name != name or name in ("", "..") for name in args.cases
    ):
        parser.error("expected distinct case directory names")
    try:
        benchmark(args)
    except (
        KeyError,
        TypeError,
        ValueError,
        OSError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
