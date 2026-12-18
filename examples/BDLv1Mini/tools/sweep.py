#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Scan BDL plans for one GEMM. All metrics are counts, not timing estimates."""

import argparse
import csv
import itertools
import tempfile

import bdl
import gemm
import numpy as np
from simulator import Machine


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    bdl.input_arguments(parser)
    parser.add_argument(
        "--mode", choices=bdl.MODES, nargs="+", default=bdl.MODES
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
    return parser.parse_args()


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
    options = itertools.product(*(getattr(args, key) for key in keys))
    rows = []
    verified = set()
    data = expected = None
    with tempfile.TemporaryDirectory(prefix="buddy-bdl-sweep-") as tmp:
        pipeline = bdl.Pipeline(tmp, args.build, args.llvm)
        pipeline.optimize(bdl.make_input(args), args.panel_k, args.passes)
        for combination in options:
            request = dict(zip(keys, combination))
            if request["resident"] == "auto":
                request["resident"] = None
            p = pipeline.lower(request)
            actual = {
                key: p[short]
                for key, short in zip(
                    keys, ("mode", "tm", "tn", "tk", *keys[4:])
                )
            }
            row = {f"request_{key}": v for key, v in zip(keys, combination)}
            row.update(actual)
            row["adjusted"] = any(
                str(actual[k]).lower() != str(v).lower()
                for k, v in request.items()
                if v is not None
            )
            program = bdl.digest(pipeline.out / "kernel.bdl.mlir")
            row["program_sha256"] = program
            row.update(p["stats"])
            row["simulated"] = False
            if args.simulate:
                if data is None:
                    data = gemm.inputs(p, args.seed)
                    expected = gemm.reference(p, *data)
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
