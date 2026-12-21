#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Run the offline matrix, including equivalence across all three issue modes."""

import argparse
import itertools
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import bdl
import device
import gemm

SHAPES = (
    (1, 1, 1),
    (16, 16, 32),
    (17, 19, 33),
    (32, 32, 256),
    (32, 32, 512),
    (32, 32, 768),
    (64, 64, 1024),
    (128, 1024, 128),
    (196, 768, 768),
    (512, 512, 512),
    (0, 19, 33),
    (17, 0, 33),
    (17, 19, 0),
    (0, 0, 0),
    # -128 * -128 repeated this many times wraps even with a zero seed.
    (1, 2, 131073),
)


def cases(full, seed):
    rng = random.Random(seed)
    if full:
        shapes = [
            *SHAPES,
            *(
                tuple(rng.randint(1, limit) for limit in (99, 101, 1541))
                for _ in range(5)
            ),
        ]
        yield from itertools.product(
            shapes, ("kn", "nk"), ("zero", "inplace", "separate"), (False, True)
        )
        yield (32, 32, 768), "strided", "inplace", False
        yield (17, 19, 33), "transpose", "zero", False
        yield (128, 1024, 128), "grid128", "inplace", False
        yield (196, 768, 768), "grid196", "inplace", False
        # A logical input alone would exceed the board's DDR window.
        # Empty output entries neither pack nor inspect these inputs.
        yield (0, 1048576, 8192), "kn", "separate", True
        yield (1048576, 0, 8192), "nk", "inplace", False
        yield (0, 0, 2147483647), "strided", "zero", True
    else:
        yield (1, 1, 1), "kn", "inplace", False
        yield (17, 19, 33), "nk", "zero", True
        yield (65, 33, 257), "kn", "separate", True
        yield (32, 32, 768), "strided", "inplace", False
        yield (17, 19, 0), "nk", "inplace", True
        yield (0, 19, 33), "kn", "zero", False
    yield (32, 32, 768), "panels", "inplace", False


def run_case(item):
    args, index, (shape, layout, initial, relu) = item
    label = (
        "x".join(map(str, shape))
        + f"-{layout}-{initial}-"
        + ("relu" if relu else "dot")
    )
    seed = args.seed + index
    if layout in ("panels", "transpose"):
        text = (
            Path(__file__).parents[1] / "gemm" / f"{layout}.mlir"
        ).read_text()
    elif layout in ("grid128", "grid196"):
        stem = "matmul128" if layout == "grid128" else "kernel"
        text = (
            bdl.ROOT / "tests/KernelContract/Inputs" / f"{stem}.contract.mlir"
        ).read_text()
    else:
        text = gemm.source(*shape, layout, initial, relu)
    result = {"case": label, "seed": seed, "modes": {}}
    with tempfile.TemporaryDirectory(prefix="bdl-case-") as tmp:
        pipeline = bdl.Pipeline(tmp, args.build, args.llvm)
        pipeline.optimize(text, 256)
        result["source_sha256"] = bdl.digest(pipeline.out / "kernel.input.mlir")
        if pipeline.grid_origin != layout.startswith("grid"):
            raise ValueError(f"{label} unexpected grid recognition")
        for mode in bdl.MODES:
            plan = pipeline.lower({"mode": mode})
            actual = (
                plan["m"],
                plan["n"],
                plan["k"],
                plan["nk"],
                plan["init"],
                plan["inplace"],
                plan["relu"],
                plan["mode"],
            )
            expected = (
                *shape,
                layout != "kn",
                initial != "zero",
                initial == "inplace",
                relu,
                mode,
            )
            if actual != expected:
                raise ValueError(f"{label} expected {expected}, got {actual}")
            # The modes share the same ARef input. Compile the host IR once.
            first = not result["modes"]
            run_host = first and not args.no_host
            validation = pipeline.validate(
                plan,
                seed,
                [0, 1],
                run_host,
                run_host and (args.check_passes or layout == "panels"),
            )
            if first:
                result.update(
                    {
                        key: validation[key]
                        for key in ("result_sha256", "matched", "host")
                    }
                )
            elif result["result_sha256"] != validation["result_sha256"]:
                raise ValueError(
                    f"{label} inconsistent output across schedules"
                )
            data = {
                "stats": plan["stats"],
                "resident": plan["resident"],
                "simulation": validation["simulations_by_queue_limit"],
            }
            if args.check_c:
                data["generated_c"] = bdl.check_generated_c(pipeline.out, plan)
            if args.reference:
                data["device"] = device.build(
                    pipeline.out,
                    args.reference,
                    replay=args.replay,
                    uart_clock_hz=args.uart_clock_hz,
                )
            data["artifacts"] = {
                name: bdl.digest(pipeline.out / name)
                for name in (
                    "plan.json",
                    "kernel.bdl.mlir",
                    "kernel.c",
                    *(
                        ("kernel.elf", "kernel.bin", "kernel.dump")
                        if args.reference
                        else ()
                    ),
                )
            }
            result["modes"][mode] = data
    bdl.write_json(args.out / f"{label}.json", result)
    return result


def run_matrix(args):
    """Keep each report private until all modes and all cases have passed."""
    items = list(cases(args.full, args.seed))
    jobs = [(args, i, case) for i, case in enumerate(items)]
    results = []
    with (
        device.bin_interpreter(args.check_bin) as args.replay,
        ProcessPoolExecutor(max_workers=args.jobs) as pool,
    ):
        for index, row in enumerate(pool.map(run_case, jobs), start=1):
            results.append(row)
            print(f"[{index}/{len(jobs)}] PASS {row['case']}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="exercise the full acceptance matrix",
    )
    parser.add_argument(
        "--check-passes",
        action="store_true",
        help="host-check each optimization separately",
    )
    parser.add_argument(
        "--check-c",
        action="store_true",
        help="execute emitted C with an emulated HAL",
    )
    parser.add_argument(
        "--no-host",
        action="store_true",
        help="only run BDL simulation and optional RV64 build",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--build", type=Path, default=bdl.ROOT / "build")
    parser.add_argument("--llvm", type=Path, default=bdl.ROOT / "llvm/build")
    parser.add_argument(
        "--reference",
        type=Path,
        help="also build and inspect every device image",
    )
    parser.add_argument("-j", "--jobs", type=int, default=1)
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument(
        "--check-bin",
        action="store_true",
        help="interpret the RV64 BIN from startup to UART (requires --reference)",
    )
    device.add_uart_option(parser)
    args = parser.parse_args()
    if args.check_bin and not args.reference:
        parser.error("--check-bin requires --reference")
    if args.check_passes and args.no_host:
        parser.error("--check-passes requires host execution")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".bdl-suite-", dir=out.parent
    ) as tmp:
        args.out = Path(tmp)
        summary = summarize(args, run_matrix(args))
        bdl.write_json(args.out / "summary.json", summary)
        out.mkdir(exist_ok=True)
        for name in (*summary["reports"], "summary.json"):
            (args.out / name).replace(out / name)
    print({key: val for key, val in summary.items() if key != "reports"})


def summarize(args, results):
    programs = [program for row in results for program in row["modes"].values()]
    return {
        "toolchain": bdl.toolchain(
            args.build,
            args.llvm,
            args.reference,
            not args.no_host,
            args.check_c,
            args.check_bin,
        ),
        "bin_replays": sum(
            p.get("device", {}).get("bin_replay") is not None for p in programs
        ),
        "generated_c_checks": sum("generated_c" in p for p in programs),
        "dynamic_issues_checked": sum(
            p["device"]["dynamic_issues_checked"]
            for p in programs
            if "device" in p
        ),
        "full": args.full,
        "check_passes": args.check_passes,
        "cases": len(results),
        "programs": len(programs),
        "simulations": sum(len(p["simulation"]) for p in programs),
        "device_builds": sum("device" in p for p in programs),
        "host_checks": sum(len(row["host"]) for row in results),
        "elements_per_mode": sum(row["matched"] for row in results),
        "board_run": False,
        "seed": args.seed,
        "reports": [row["case"] + ".json" for row in results],
    }


if __name__ == "__main__":
    main()
