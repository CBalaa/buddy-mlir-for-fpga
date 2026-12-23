#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Scan BDL plans for one GEMM, optionally estimating ARef and BDL timing offline."""

import argparse
import csv
import itertools
import tempfile
from pathlib import Path

import aref_replay
import bdl
import gemm
import mapping
import numpy as np
import physical_machine
import physical_timing
from simulator import Machine

POINTS = ("drain_at", "prefetch_at", "writeback_at", "writeback_wait_at")
OPTIONAL_PLACEMENT = {
    "last_use": False,
    "acc_handoff": 0,
    "pin_first_a": False,
    "direct_cd": False,
}
PLACEMENT = (
    *POINTS,
    "input_stages",
    "acc_groups",
    "interleave_cd",
    "input_events",
    *OPTIONAL_PLACEMENT,
)


def positive(value):
    count = int(value)
    if count <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return count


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
        "--banks",
        choices=("split", "compact", "colored"),
        nargs="+",
        default=["split"],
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
    parser.add_argument(
        "--timing-v2",
        action="store_true",
        help="estimate instruction cycles from each distinct plan without a device build",
    )
    parser.add_argument(
        "--physical-machine-v2",
        type=Path,
        metavar="JSON",
        help="instruction timing overrides (implies --timing-v2)",
    )
    parser.add_argument(
        "--top-v2",
        type=positive,
        metavar="N",
        help="also list the N fastest distinct plans by V2 cycles (implies --timing-v2)",
    )
    parser.add_argument("--event-consumer", choices=("rvm", "rvv"), nargs="+")
    parser.add_argument("--defer-drain", action="store_true")
    for key, command in zip(
        POINTS,
        ("E2 wait", "input prefetch", "D writeback", "E3 wait for tile t-2"),
    ):
        parser.add_argument(
            "--" + key.replace("_", "-"),
            type=positive,
            nargs="+",
            metavar="MMA",
            help=f"issue {command} after these one-based MMA indices",
        )
    parser.add_argument("--input-stages", choices=(2, 3), type=int, nargs="+")
    parser.add_argument("--acc-groups", choices=(1, 2), type=int, nargs="+")
    parser.add_argument(
        "--interleave-cd",
        choices=("true", "false"),
        nargs="*",
        help="interleave C loads and D stores (bare flag means true)",
    )
    parser.add_argument(
        "--input-events", choices=("split", "merged"), nargs="+"
    )
    for flag in ("--last-use", "--pin-first-a", "--direct-cd"):
        parser.add_argument(flag, choices=("true", "false"), nargs="*")
    parser.add_argument("--acc-handoff", type=int, nargs="+")
    args = parser.parse_args()
    args.timing_v2 = (
        args.timing_v2
        or args.physical_machine_v2 is not None
        or args.top_v2 is not None
    )
    if (args.order or args.timing_v2) and not args.pipeline:
        args.pipeline = ["both"]
    if not args.order:
        args.order = ["nm"]
    if not args.mode:
        args.mode = [None] if args.pipeline else bdl.MODES
    for flag in ("interleave_cd", "last_use", "pin_first_a", "direct_cd"):
        values = getattr(args, flag)
        if values is not None:
            setattr(args, flag, [s == "true" for s in values or ["true"]])
    if any(getattr(args, key) is not None for key in PLACEMENT):
        if not (
            args.event_consumer == ["rvv"]
            and args.defer_drain
            and args.pipeline
            and set(args.pipeline) <= {"inter", "both"}
            and args.mode == ["double-buffer"]
        ):
            parser.error(
                "independent issue points require --event-consumer rvv "
                "--defer-drain --pipeline both|inter --mode double-buffer"
            )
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


def timing_v2(plan, config):
    # Plan expansion excludes scalar address arithmetic, spills and branches.
    # Re-evaluate shortlisted programs with bdl.py --reference --timing-v2.
    metrics = physical_machine.simulate(plan, config)["metrics"]
    return {
        "physical_v2_cycles": metrics["cycles"],
        "physical_v2_instructions": metrics["instructions"],
        "physical_v2_issue_utilization": metrics["e6_issue_utilization"],
        "physical_v2_mma_utilization": metrics["unit_utilization"].get(
            "m.mma", 0
        ),
    }


def scan(args, *, rejected=None):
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
    dimensions = {key: getattr(args, key) for key in keys}
    if args.event_consumer:
        dimensions["event_consumer"] = args.event_consumer
    if args.defer_drain:
        dimensions["defer_drain"] = [True]
    if any(getattr(args, key) is not None for key in PLACEMENT):
        for key in PLACEMENT:
            dimensions[key] = getattr(args, key) or [None]
    options = itertools.product(
        args.pipeline or [None],
        args.order,
        *dimensions.values(),
    )
    config = (
        physical_machine.configuration(args.physical_machine_v2)
        if args.timing_v2
        else None
    )
    rows = []
    estimates = {}
    if rejected is None:
        rejected = []
    verified = set()
    data = expected = None
    with tempfile.TemporaryDirectory(prefix="buddy-bdl-sweep-") as tmp:
        pipeline = bdl.Pipeline(tmp, args.build, args.llvm)
        pipeline.optimize(
            bdl.make_input(args),
            args.panel_k,
            emit_default_aref=not args.pipeline,
        )
        ideal = None
        current = None
        for policy, order, *combination in options:
            # Keep the ideal graph fixed as physical tile sizes, depths and
            # banks vary. kernel.scheduled.mlir is reused for this entire group.
            if policy and current != (policy, order):
                current = (policy, order)
                ideal = pipeline.schedule(policy, order)
                replayed = False
            request = dict(zip(dimensions, combination))
            if request["resident"] == "auto":
                request["resident"] = None
            try:
                p = pipeline.lower(request, scheduled=ideal is not None)
            except RuntimeError as exc:
                # The Cartesian product can contain infeasible placements.
                # Only skip an explicit planner diagnostic. Verification,
                # code generation and numerical errors remain hard failures.
                _, diagnostic, message = str(exc).partition(
                    "error: cannot plan BDL GEMM: "
                )
                if "drain_at" not in request or not diagnostic:
                    raise
                rejected.append(
                    {
                        "pipeline": policy,
                        "order": order,
                        **request,
                        "reason": message.splitlines()[0],
                    }
                )
                continue
            actual = {
                key: p[short]
                for key, short in zip(
                    keys, ("mode", "tm", "tn", "tk", *keys[4:])
                )
            }
            if args.event_consumer:
                actual["event_consumer"] = p.get("event_consumer", "rvm")
            if args.defer_drain:
                actual["defer_drain"] = p.get("defer_drain", False)
            if "drain_at" in request:
                for key in PLACEMENT:
                    actual[key] = (
                        p[key] if key in p else OPTIONAL_PLACEMENT[key]
                    )
            row = {
                f"request_{key}": v for key, v in zip(dimensions, combination)
            }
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
            if config is not None:
                if program not in estimates:
                    estimates[program] = timing_v2(p, config)
                row.update(estimates[program])
                cycles = row["physical_v2_cycles"]
                logical = row["ideal_cycles"]
                row["physical_v2_efficiency"] = (
                    logical / cycles if logical and cycles else None
                )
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
        if not rows:
            raise ValueError(
                f"no feasible BDL candidate: {rejected[0]['reason']}"
            )
        metadata = {
            "seed": args.seed,
            "panel_k": args.panel_k,
            "input_sha256": bdl.digest(pipeline.out / "kernel.input.mlir"),
            "kernel": {
                key: p[key]
                for key in ("m", "n", "k", "nk", "init", "inplace", "relu")
            },
            "toolchain": bdl.toolchain(
                args.build, args.llvm, None, False, False
            ),
        }
        if config is not None:
            metadata["physical_v2"] = {
                "offline_estimate": True,
                "source": "plan",
                "machine": config,
                "distinct_estimates": len(estimates),
            }
    return rows, len(verified), metadata


def main():
    args = parse_args()
    rejected = []
    try:
        rows, simulations, metadata = scan(args, rejected=rejected)
    except (ValueError, RuntimeError, OSError) as error:
        raise SystemExit(str(error)) from error
    extra = {}
    if rejected:
        extra["rejected"] = rejected
        print(f"Rejected infeasible placements: {len(rejected)}")
    if args.top_v2:
        distinct = {}
        for row in rows:
            distinct.setdefault(row["program_sha256"], row)
        best = sorted(distinct.values(), key=lambda r: r["physical_v2_cycles"])[
            : args.top_v2
        ]
        extra["top_v2"] = best
        for row in best:
            print(
                f"OFFLINE ESTIMATE V2 plan cycles={row['physical_v2_cycles']} program={row['program_sha256']}"
            )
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
            **extra,
        },
    )
    print(f"PASS candidates={len(rows)} distinct_simulations={simulations}")
    print(args.out / "sweep.csv")


if __name__ == "__main__":
    main()
