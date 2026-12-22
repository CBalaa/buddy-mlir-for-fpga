#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Scan BDL plans for one GEMM, optionally estimating ARef and BDL timing offline."""

import argparse
import csv
import itertools
import tempfile

import aref_replay
import bdl
import gemm
import mapping
import numpy as np
import physical_timing
from simulator import Machine


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    bdl.input_arguments(parser)
    parser.add_argument(
        "--pipeline",
        choices=bdl.PIPELINES,
        nargs="+",
        help="map these ARef policies to BDL and estimate both timelines offline",
    )
    parser.add_argument(
        "--order",
        choices=("auto", "nm", "mn"),
        nargs="+",
        help="logical tile traversal (default nm, implies --pipeline both)",
    )
    parser.add_argument(
        "--mode",
        choices=bdl.MODES,
        nargs="+",
        help="default scans all modes, or follows the mapper with --pipeline",
    )
    parser.add_argument("--tile-m", type=int, nargs="+", default=[32])
    parser.add_argument("--tile-n", type=int, nargs="+", default=[32])
    parser.add_argument("--tile-k", type=int, nargs="+", default=[256])
    parser.add_argument(
        "--depth", choices=(1, 2), type=int, nargs="+", default=[2]
    )
    parser.add_argument(
        "--groups", choices=(1, 2), type=int, nargs="+", default=[2]
    )
    parser.add_argument(
        "--banks", choices=("split", "compact"), nargs="+", default=["split"]
    )
    parser.add_argument(
        "--resident",
        choices=("true", "false", "auto"),
        nargs="+",
        default=["auto"],
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="compare each distinct emitted program with i64",
    )
    args = parser.parse_args()
    if args.order and not args.pipeline:
        args.pipeline = ["both"]
    if not args.order:
        args.order = ["nm"]
    if not args.mode:
        args.mode = [None] if args.pipeline else bdl.MODES
    if (
        args.pipeline
        and "inter" in args.pipeline
        and "merge-ab-drain" in args.mode
    ):
        parser.error(
            "merge-ab-drain requires panel pipelining and cannot map inter"
        )
    return args


def timing(ideal, plan, order):
    # The scan consumes whole-program metrics only. Replay all issues while
    # retaining no per-instruction trace for the potentially large grid.
    physical = physical_timing.simulate(plan, {"trace_limit": 0})
    projection = mapping.analyze(ideal, physical, plan)
    if projection["reason"] == "useful work mismatch":
        raise ValueError("ARef and BDL disagree about valid GEMM work")
    fields = {
        "request_pipeline": ideal["pipeline"],
        "pipeline": projection["actual"],
        "request_order": order,
        "ideal_order": ideal["order"],
        "order": plan["order"],
        "retiled": projection["retile"]["changed"],
    }
    for name in (
        "offline_estimate",
        "ideal_cycles",
        "physical_cycles",
        "efficiency",
        "comparable",
        "reason",
    ):
        fields[name] = projection[name]
    for name, report in (("ideal", ideal), ("physical", physical)):
        for unit in ("copy", "matrix", "vector"):
            fields[f"{name}_{unit}_utilization"] = report["metrics"][
                "utilization"
            ].get(unit, 0)
    return fields


def scan(args):
    keys = (
        "mode",
        "tile_m",
        "tile_n",
        "tile_k",
        "depth",
        "groups",
        "banks",
        "resident",
    )
    options = itertools.product(
        args.pipeline or [None],
        args.order,
        *(getattr(args, key) for key in keys),
    )
    rows = []
    verified = set()
    data = expected = None
    with tempfile.TemporaryDirectory(prefix="buddy-bdl-sweep-") as tmp:
        pipeline = bdl.Pipeline(tmp, args.build, args.llvm)
        pipeline.optimize(bdl.make_input(args), args.panel_k, args.passes)
        ideal = None
        current = None
        for policy, order, *combination in options:
            # Keep the ideal graph fixed as physical tile sizes, depths and
            # banks vary. kernel.scheduled.mlir is reused for this entire group.
            if policy and current != (policy, order):
                current = (policy, order)
                ideal = pipeline.schedule(policy, order)
                replayed = False
            request = dict(zip(keys, combination))
            if request["resident"] == "auto":
                request["resident"] = None
            p = pipeline.lower(request, scheduled=ideal is not None)
            actual = {
                key: p[short]
                for key, short in zip(
                    keys, ("mode", "tm", "tn", "tk", *keys[4:])
                )
            }
            row = {f"request_{key}": v for key, v in zip(keys, combination)}
            row.update(actual)
            changes = [
                k
                for k, v in request.items()
                if v is not None and str(actual[k]).lower() != str(v).lower()
            ]
            if ideal is not None:
                row["request_mode"] = request["mode"] or "auto"
                row.update(timing(ideal, p, order))
                if row["pipeline"] != policy:
                    changes.append("pipeline")
                if row["order"] != ideal["order"]:
                    changes.append("order")
                row["adjustments"] = ",".join(changes)
            row["adjusted"] = bool(changes)
            program = bdl.digest(pipeline.out / "kernel.bdl.mlir")
            row["program_sha256"] = program
            row.update(p["stats"])
            row["simulated"] = False
            if args.simulate:
                if data is None:
                    data = gemm.inputs(p, args.seed)
                    expected = gemm.reference(p, *data)
                if ideal is not None and not replayed:
                    aref_replay.validate(ideal, p, data, expected)
                    replayed = True
                if program not in verified:
                    output, _ = Machine(p, *data).run()
                    np.testing.assert_array_equal(output, expected)
                    verified.add(program)
                row["simulated"] = True
            rows.append(row)
        metadata = {
            "seed": args.seed,
            "panel_k": args.panel_k,
            "passes": args.passes,
            "input_sha256": bdl.digest(pipeline.out / "kernel.input.mlir"),
            "kernel": {
                key: p[key]
                for key in ("m", "n", "k", "nk", "init", "inplace", "relu")
            },
            "toolchain": bdl.toolchain(
                args.build, args.llvm, None, False, False
            ),
        }
    return rows, len(verified), metadata


def main():
    args = parse_args()
    rows, simulations, metadata = scan(args)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "sweep.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    bdl.write_json(
        args.out / "sweep.json",
        {
            "metadata": metadata,
            "estimates": rows,
            "adjusted_candidates": sum(row["adjusted"] for row in rows),
            "distinct_programs": len({row["program_sha256"] for row in rows}),
            "distinct_simulations": simulations,
            "board_measurements": [],
        },
    )
    print(f"PASS candidates={len(rows)} distinct_simulations={simulations}")
    print(args.out / "sweep.csv")


if __name__ == "__main__":
    main()
