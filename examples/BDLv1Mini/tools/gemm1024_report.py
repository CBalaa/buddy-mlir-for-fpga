#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Recheck two rounds of GEMM 1024 SystemC evidence and apply the 1.05x limit."""

import argparse
import json
from pathlib import Path

import gemm1024 as bench

ORDER = ("official", "baseline", "candidate")


def inspect_run(path, arrays):
    result = json.loads((path / "result.json").read_text())
    build = json.loads((path / "build.json").read_text())
    kernel = (path / "kernel.bin").read_bytes()
    if (
        result["pass"] is not True
        or result["board_run"] is not False
        or result["fixture_sha256"] != bench.FIXTURE
        or result["logical_sha256"]
        != {k: bench.sha(v.tobytes()) for k, v in arrays.items()}
        or result["kernel_sha256"] != bench.sha(kernel)
        or result["kernel_sha256"] != build["kernel_sha256"]
        or result["hardware_lock"]["hardware_tag"] != "ra-hl28-patch18"
        or result["hardware_lock"]["clock_hz"]
        != bench.device.DEFAULT_UART_CLOCK
        or type(result["cycles"]) is not int
        or not result["cycles"]
        or bench.status(path) != result["cycles"]
    ):
        raise ValueError(f"{path} failed identity or UART check")
    cfg = None
    if result["variant"] == "official":
        if bench.sha(kernel[0x1FA:0x25AE]) != bench.OFFICIAL:
            raise ValueError(f"{path} has a different official case_invoke")
        result["timed_sha256"] = bench.sha(kernel[0x20A:0x25AE])
    else:
        generated = (path / "kernel.c").read_text()
        cfg = bench.device.selftest_config(generated)
        if (
            bench.sha(generated.encode()) != build["kernel_c_sha256"]
            or bench.sha((path / "plan.json").read_bytes())
            != build["plan_sha256"]
            or build["layout"] != cfg
            or (
                result["variant"] == "baseline"
                and build["kernel_c_sha256"] != bench.BASELINE
            )
        ):
            raise ValueError(
                f"{path} generated code differs from the compiled source"
            )
        result["plan_sha256"] = build["plan_sha256"]
        result["kernel_c_sha256"] = build["kernel_c_sha256"]
    encoded = bench.encode(arrays, cfg)
    image = (path / "image.bin").read_bytes()
    if (
        image != bench.image(kernel, encoded)
        or result["image_sha256"] != bench.sha(image)
        or build["image_sha256"] != result["image_sha256"]
    ):
        raise ValueError(f"{path} inconsistent input image")
    for key in ("WARM", "D"):
        checked = bench.verify((path / f"{key}.bin").read_bytes(), encoded["D"])
        if result[key] != checked:
            raise ValueError(f"{path} inconsistent {key} readback")
    return result


def summarize(samples):
    if [s["variant"] for s in samples] != list(ORDER * 2):
        raise ValueError(
            "expected official, baseline, candidate repeated twice"
        )
    for earlier, later in zip(samples, samples[1:]):
        if earlier["started"] >= later["started"]:
            raise ValueError("invalid launch order")
    for key in ("model_sha256", "hardware_lock", "logical_sha256", "timer"):
        if any(row[key] != samples[0][key] for row in samples):
            raise ValueError(f"{key} changed between runs")
    cycles = {}
    hashes = {}
    for variant in ORDER:
        pair = [s for s in samples if s["variant"] == variant]
        for key in ("image_sha256", "plan_sha256", "kernel_c_sha256"):
            if pair[0].get(key) != pair[1].get(key):
                raise ValueError(f"{variant} {key} changed between runs")
        hashes[variant] = pair[0]["kernel_sha256"]
        cycles[variant] = [s["cycles"] for s in pair]

    official, baseline, candidate = (cycles[k] for k in ORDER)
    spread = {k: max(v) - min(v) for k, v in cycles.items()}
    # Compare integer sums to avoid rounding an out-of-budget mean down.
    passed = 20 * sum(candidate) <= 21 * sum(official)
    return {
        "pass": passed,
        "cycles": cycles,
        "mean_cycles": {k: sum(v) / 2 for k, v in cycles.items()},
        "spread_cycles": spread,
        "candidate_over_official": sum(candidate) / sum(official),
        "candidate_minus_official_cycles": (sum(candidate) - sum(official)) / 2,
        "budget_cycles": sum(official) * 21 / 40,
        "budget_headroom_cycles": (21 * sum(official) - 20 * sum(candidate))
        / 40,
        "baseline_reduction_pct": (1 - sum(candidate) / sum(baseline)) * 100,
        "stable_improvement": hashes["baseline"] != hashes["candidate"]
        and max(candidate) < min(baseline)
        and sum(baseline) - sum(candidate)
        > 2 * max(spread["baseline"], spread["candidate"]),
        "matched_per_call": bench.CELLS,
        "kernel_sha256": hashes,
        "image_sha256": {s["variant"]: s["image_sha256"] for s in samples},
        "logical_sha256": samples[0]["logical_sha256"],
        "model_sha256": samples[0]["model_sha256"],
        "hardware_lock": samples[0]["hardware_lock"],
        "timer": samples[0]["timer"],
        "board_run": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument(
        "samples", type=Path, nargs=6, help="six directories in launch order"
    )
    args = parser.parse_args()
    arrays, wrapped = bench.fixture(args.fixture)
    samples = [inspect_run(p, arrays) for p in args.samples]
    result = summarize(samples)
    result.update(
        fixture_sha256=bench.FIXTURE,
        wrapped=wrapped,
        readbacks=[
            {
                "variant": s["variant"],
                "cycles": s["cycles"],
                "method": s.get("readback", "runner H2SC after UART DONE"),
                "WARM": s["WARM"],
                "D": s["D"],
            }
            for s in samples
        ],
        official_timed_sha256=samples[0]["timed_sha256"],
        plan_sha256={
            s["variant"]: s["plan_sha256"]
            for s in samples
            if "plan_sha256" in s
        },
        kernel_c_sha256={
            s["variant"]: s["kernel_c_sha256"]
            for s in samples
            if "kernel_c_sha256" in s
        },
    )
    print(json.dumps(result, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
