#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Compile and compare serial, intra, inter and both with offline timing."""

import json
import subprocess
from copy import copy

import bdl
import timeline


def identity(validation):
    """The workload must agree even if the target changes tiling or reuse."""
    plan = validation["plan"]
    if (
        validation["aref_replay"]["matched"] != validation["matched"]
        or not validation["plan_matches_emitted_program"]
        or not validation["simulations_by_queue_limit"]
        or validation["matched"] != plan["m"] * plan["n"]
    ):
        raise ValueError("missing or incomplete device program validation")
    return {
        "kernel": {
            key: plan[key]
            for key in ("m", "n", "k", "nk", "init", "inplace", "relu")
        },
        "input_sha256": validation["artifacts"]["kernel.input.mlir"],
        "seed": validation["seed"],
        "reference": validation["reference"],
        "matched": validation["matched"],
        "result_sha256": validation["result_sha256"],
    }


def summarize(out):
    """Cross-check the independently compiled programs before comparing."""
    common = None
    rows = []
    for name in bdl.PIPELINES:
        path = out / name
        validation = json.loads((path / "validation.json").read_text())
        info = identity(validation)
        if info["input_sha256"] != bdl.digest(path / "kernel.input.mlir"):
            raise ValueError(f"{name}: input changed since validation")
        if common is None:
            common = info
        for key in info:
            if info[key] != common[key]:
                raise ValueError(f"{name}: {key} differs from serial")
        plan = validation["plan"]
        mapping = validation["mapping"]
        if mapping["pipeline"] != name or mapping["actual"] != plan["pipeline"]:
            raise ValueError(f"{name}: inconsistent pipeline mapping")
        row = {
            "path": name,
            "pipeline": name,
            "actual": mapping["actual"],
            "efficiency": mapping["efficiency"],
            "reason": mapping["reason"],
            "logical": validation["options"]["aref"],
            "configuration": {
                key: plan[key]
                for key in (
                    "tm",
                    "tn",
                    "tk",
                    "order",
                    "mode",
                    "depth",
                    "resident",
                )
            },
        }
        for kind in ("ideal", "physical"):
            metrics = json.loads((path / f"{kind}_metrics.json").read_text())
            if (
                metrics["makespan"] != mapping[f"{kind}_cycles"]
                or not metrics["offline_estimate"]
                or metrics["board_run"]
            ):
                raise ValueError(f"{name}: inconsistent {kind} timing")
            row[kind] = metrics
        rows.append(row)
    return {
        "offline_estimate": True,
        "board_run": False,
        **common,
        "rows": rows,
    }


def compare(args):
    if args.pipeline is not None:
        raise ValueError("compare.py runs all four strategies, omit --pipeline")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in bdl.PIPELINES:
        run = copy(args)
        run.pipeline = name
        run.timing = True
        run.out = out / name
        bdl.compile_kernel(run)
        # Once the first trace changes the old summary becomes misleading.
        if name == bdl.PIPELINES[0]:
            for suffix in ("html", "json"):
                (out / f"comparison.{suffix}").unlink(missing_ok=True)
    report = summarize(out)
    kernel = report["kernel"]
    shape = " × ".join(str(kernel[key]) for key in "mnk")
    op = "GEMM + ReLU" if kernel["relu"] else "GEMM"
    title = f"{shape} {op} · 流水策略对照 · {report['matched']:,} 项逐位一致"
    timeline.compare(report["rows"], out / "comparison.html", title)
    bdl.write_json(out / "comparison.json", report)
    return report


def main():
    args = bdl.parse_args()
    try:
        report = compare(args)
    except (
        ValueError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as error:
        raise SystemExit(str(error)) from error
    print(
        f"PASS matched={report['matched']} result_sha256={report['result_sha256']}"
    )
    print("Offline model estimates (cycles)")
    for row in report["rows"]:
        print(
            f"{row['pipeline']:<6} actual={row['actual']:<6} "
            f"ideal={row['ideal']['makespan']} physical={row['physical']['makespan']}"
        )
    print(args.out / "comparison.html")


if __name__ == "__main__":
    main()
