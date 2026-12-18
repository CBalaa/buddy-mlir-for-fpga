#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Move one BDL operation and independently execute each accepted schedule."""

import argparse
import json
import os
import random
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import bdl
import gemm
import numpy as np
from simulator import Machine

# Include both short tails, a resident B, the first slot overwrite and
# several steady-state iterations in each of the two dual-slot modes.
CASES = (
    ("serial", (33, 2, 8), (16, 16, 32), "compact", True),
    ("double-buffer", (33, 2, 64), (16, 16, 32), "compact", True),
    ("merge-ab-drain", (33, 2, 64), (16, 16, 32), "split", True),
    ("serial", (33, 2, 0), (16, 16, 32), "split", True),
    ("double-buffer", (3, 4, 768), (32, 32, 256), "split", False),
    ("merge-ab-drain", (3, 4, 768), (16, 16, 256), "compact", True),
    ("double-buffer", (3, 4, 513), (16, 16, 32), "compact", False),
    ("merge-ab-drain", (3, 4, 513), (16, 16, 32), "split", False),
)
LIMITS = (0, 1, 3)


def moves(n, limit, seed):
    # Leave the initial configuration in place. The destination index
    # is relative to the list after removing the selected operation.
    choices = [(i, j) for i in range(1, n - 1) for j in range(1, n) if i != j]
    if len(choices) > limit:
        return random.Random(seed).sample(choices, limit)
    return choices


def check_case(item):
    index, args = item
    mode, shape, tile, banks, resident = CASES[index]
    options = {
        "mode": mode,
        "tile_m": tile[0],
        "tile_n": tile[1],
        "tile_k": tile[2],
        "banks": banks,
        "resident": resident,
    }
    seed = args.seed + index
    layout = ("nk", "kn")[index % 2]
    with tempfile.TemporaryDirectory(prefix="bdl-stress-") as tmp:
        pipeline = bdl.Pipeline(tmp, args.build, args.llvm)
        pipeline.optimize(gemm.source(*shape, layout, "inplace", True), 256)
        base = pipeline.lower(options)
        lines = (Path(tmp) / "kernel.bdl.mlir").read_text().strip().splitlines()
    ops = lines[2:-2]
    if len(ops) != len(base["program"]) or not all(
        line.strip().startswith("bdl." + op["op"])
        for line, op in zip(ops, base["program"])
    ):
        raise ValueError("expected one printed line per BDL instruction")
    data = gemm.inputs(base, seed)
    expected = gemm.reference(base, *data)
    accepted = rejected = 0
    for i, j in moves(len(ops), args.limit, seed + 1000):
        candidate = ops.copy()
        candidate.insert(j, candidate.pop(i))
        text = "\n".join([*lines[:2], *candidate, *lines[-2:], ""])
        try:
            result = subprocess.run(
                [
                    pipeline.bin / "buddy-opt",
                    "--bdl-verify",
                    "--bdl-print-plan",
                    "-o",
                    os.devnull,
                ],
                input=text,
                text=True,
                capture_output=True,
                timeout=30,
            )
            if result.returncode == 1 and "error:" in result.stderr:
                rejected += 1
                continue
            result.check_returncode()
            program = json.loads(result.stderr)
            for limit in LIMITS:
                output, _ = Machine(program, *data, queue_limit=limit).run()
                np.testing.assert_array_equal(output, expected)
            accepted += 1
        except Exception as error:
            path = args.out / f"case-{index}-move-{i}-{j}.mlir"
            path.write_text(text)
            raise RuntimeError(f"failed schedule saved in {path}") from error
    return {
        "shape": shape,
        "mode": mode,
        "tile": tile,
        "banks": banks,
        "resident": base["resident"],
        "seed": seed,
        "layout": layout,
        "accepted": accepted,
        "rejected": rejected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=bdl.ROOT / "build")
    parser.add_argument("--llvm", type=Path, default=bdl.ROOT / "llvm/build")
    parser.add_argument("-o", "--out", required=True, type=Path)
    parser.add_argument("-j", "--jobs", type=int, default=1)
    parser.add_argument(
        "--limit",
        type=int,
        default=1800,
        help="maximum sampled moves per program",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.jobs < 1 or args.limit < 1 or args.seed < 0:
        parser.error("jobs and limit must be positive, seed nonnegative")
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(
            pool.map(check_case, ((i, args) for i in range(len(CASES))))
        )
    accepted = sum(row["accepted"] for row in rows)
    rejected = sum(row["rejected"] for row in rows)
    summary = {
        "moves": accepted + rejected,
        "accepted": accepted,
        "rejected": rejected,
        "simulations": accepted * len(LIMITS),
        "queue_limits": LIMITS,
        "cases": rows,
    }
    bdl.write_json(args.out / "stress.json", summary)
    print(
        f"PASS moves={accepted + rejected} accepted={accepted} rejected={rejected} "
        f"simulations={summary['simulations']}"
    )


if __name__ == "__main__":
    main()
