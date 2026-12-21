#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Compile and validate one INT8 GEMM with the Buddy ARef/BDLv1-mini pipeline."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import tempfile
from pathlib import Path

import device
import gemm
import host
import numpy as np
from simulator import Machine

ROOT = Path(__file__).resolve().parents[3]
OPTIMIZATIONS = ("canonicalize", "combine", "reuse", "lifetime", "schedule")
MODES = ("serial", "double-buffer", "merge-ab-drain")
OPTIONAL_OUTPUTS = {
    "kernel.bin",
    "kernel.elf",
    "kernel.dump",
    "kernel.grid.host.mlir",
    *(f"kernel.{name}.sync.mlir" for name in OPTIMIZATIONS),
}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def toolchain(build, llvm, reference, native, check_c, check_bin=False):
    """Record comparable build identities without exposing local paths."""
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    tools = {
        "buddy_opt": build / "bin/buddy-opt",
        "buddy_translate": build / "bin/buddy-translate",
    }
    if native:
        tools["clang"] = llvm / "bin/clang"
    if check_c:
        tools["host_cc"] = "cc"
    if check_bin:
        tools["host_cxx"] = "c++"
    if reference:
        tools.update(
            riscv_gcc=device.PREFIX + "gcc",
            riscv_objdump=device.PREFIX + "objdump",
        )
        if reference.is_file():
            versions["reference_sha256"] = digest(reference)
    for key, executable in tools.items():
        output = subprocess.check_output([executable, "--version"], text=True)
        # LLVM's first line is the project name, followed by the version.
        versions[key] = next(
            (
                line.strip()
                for line in output.splitlines()
                if line.strip().startswith("LLVM version ")
            ),
            output.splitlines()[0],
        )
    return versions


def check_generated_c(out, plan):
    """Exercise the emitted loops, packer and board self-test with host HAL primitives."""
    with tempfile.TemporaryDirectory(prefix="bdl-host-device-") as tmp:
        exe = Path(tmp) / "selftest"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O2",
                "-I",
                out,
                "-I",
                device.RUNTIME,
                Path(__file__).with_name("host_device.c"),
                "-o",
                exe,
            ],
            check=True,
        )
        uart = subprocess.check_output([exe], text=True).strip()
    count = plan["m"] * plan["n"]
    if uart != f"BDL PASS matched={count} guards=pass cycles=0x0":
        raise ValueError(f"unexpected host HAL self-test output {uart!r}")
    return {"matched": count, "guards": True, "emulated_hal": True}


def options_string(options):
    params = " ".join(
        f"{name.replace('_', '-')}={str(value).lower()}"
        for name, value in options.items()
        if value is not None
    )
    return f"--bdl-plan={params}" if params else "--bdl-plan"


class Pipeline:
    """Every phase consumes the serialized output of the preceding phase."""

    def __init__(self, out, build, llvm):
        self.out = Path(out)
        self.bin = Path(build).resolve() / "bin"
        self.llvm = Path(llvm).resolve()

    def run(self, src, dest, *passes, tool="buddy-opt", report=False):
        cmd = [self.bin / tool, self.out / src, *passes, "-o", self.out / dest]
        result = subprocess.run(cmd, text=True, stderr=subprocess.PIPE)
        if result.returncode:
            raise RuntimeError(
                f"{tool} failed on {src} {' '.join(passes)}\n{result.stderr}"
            )
        if report:
            try:
                return json.loads(result.stderr)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid compiler plan report\n{result.stderr}"
                ) from error
        if result.stderr:
            print(result.stderr, end="")

    def optimize(self, text, panel_k, passes="all"):
        (self.out / "kernel.input.mlir").write_text(text)
        self.run(
            "kernel.input.mlir",
            "kernel.tile.mlir",
            f"--aref-tile-gemm=panel-k={panel_k}",
        )
        # The tile pass already verifies any existing Contract before
        # rewriting and re-annotates only when the task graph changes.
        # Inspect the canonical module header, never comments in the input.
        tile = (self.out / "kernel.tile.mlir").read_text()
        annotated = re.search(r"^module\b.*\bcontract\.version\s*=", tile, re.M)
        self.grid_origin = "aref.source_grid = " in tile
        annotate = [] if annotated else ["--kernel-contract-annotate"]
        self.run(
            "kernel.tile.mlir",
            "kernel.contract.mlir",
            *annotate,
            "--kernel-contract-verify",
        )
        self.run(
            "kernel.contract.mlir",
            "kernel.aref.mlir",
            "--convert-contract-to-aref",
            "--aref-verify",
        )
        flags = []
        if passes == "all":
            flags = ["--aref-optimize"]
        elif passes != "none":
            for name in passes.split(","):
                if name not in OPTIMIZATIONS:
                    raise ValueError(f"unknown ARef optimization {name}")
                flags.append(f"--aref-{name}")
        self.run(
            "kernel.aref.mlir", "kernel.optimized.mlir", *flags, "--aref-verify"
        )

    def lower(self, options):
        before = self.run(
            "kernel.optimized.mlir",
            "kernel.planned.mlir",
            options_string(options),
            "--bdl-plan-verify",
            "--bdl-print-plan",
            report=True,
        )
        self.run(
            "kernel.planned.mlir",
            "kernel.bdl.mlir",
            "--bdl-emit",
            "--bdl-verify",
        )
        after = self.run(
            "kernel.bdl.mlir",
            os.devnull,
            "--bdl-verify",
            "--bdl-print-plan",
            report=True,
        )
        if before != after:
            raise ValueError("serialized plan and emitted BDL program differ")
        write_json(self.out / "plan.json", after)
        self.run(
            "kernel.bdl.mlir", "kernel.c", "--bdl-to-c", tool="buddy-translate"
        )
        return after

    def validate(self, plan, seed, limits, run_host, check_passes):
        data = gemm.inputs(plan, seed)
        expected = gemm.reference(plan, *data)
        simulations = {}
        for limit in limits:
            result, counts = Machine(plan, *data, queue_limit=limit).run()
            np.testing.assert_array_equal(result, expected)
            simulations[str(limit)] = counts

        hosts = {}
        if run_host:
            abi = host.read_abi(self.out / "kernel.tile.mlir", plan)
            src = "kernel.input.mlir"
            if self.grid_origin:
                # Run the original PID-indexed program, including the original
                # conditional and tail stores, under explicit host launch loops.
                wrapper = "kernel.grid.host.mlir"
                self.run(src, wrapper, "--aref-wrap-grid-host")
                # A recompiled ranked Contract can carry the original grid
                # for provenance without needing a host launch.
                if "aref.host_grid" in (self.out / wrapper).read_text():
                    src = wrapper
                else:
                    (self.out / wrapper).unlink()
            for name, path in (("input", src), ("tile", "kernel.tile.mlir")):
                hosts[name] = host.validate(
                    self.llvm, self.out / path, plan, data, expected, **abi
                )
            if src == "kernel.grid.host.mlir":
                hosts["input"]["grid_launch"] = True
        for name in (
            "aref",
            "optimized",
            *(OPTIMIZATIONS if check_passes else ()),
        ):
            extra = () if name in ("aref", "optimized") else (f"--aref-{name}",)
            src = (
                "kernel.optimized.mlir"
                if name == "optimized"
                else "kernel.aref.mlir"
            )
            dest = f"kernel.{name}.sync.mlir"
            self.run(
                src,
                dest,
                *extra,
                "--aref-verify",
                "--lower-aref-to-sync",
                "--kernel-contract-verify",
            )
            if run_host:
                hosts[name] = host.validate(
                    self.llvm, self.out / dest, plan, data, expected, **abi
                )
        return {
            "seed": seed,
            "matched": expected.size,
            "reference": "signed i64, low 32 bits, optional signed ReLU",
            "result_sha256": hashlib.sha256(
                expected.astype("<i4").tobytes()
            ).hexdigest(),
            "host": hosts,
            "simulations_by_queue_limit": simulations,
            "plan_matches_emitted_program": True,
            "board_run": False,
            "device": None,
        }


def make_input(args):
    if args.input is not None:
        if args.shape or args.layout or args.initial or args.relu:
            raise ValueError(
                "layout, initialization and ReLU of a file come from its MLIR"
            )
        return args.input.read_text()
    if not args.shape:
        raise ValueError("provide an input MLIR file or --shape M N K")
    return gemm.source(
        *args.shape, args.layout or "kn", args.initial or "inplace", args.relu
    )


def input_arguments(parser):
    parser.add_argument(
        "input", nargs="?", type=Path, help="static GEMM MLIR or Contract v1"
    )
    parser.add_argument(
        "--shape",
        nargs=3,
        type=int,
        metavar=("M", "N", "K"),
        help="generate an ordinary linalg.matmul input",
    )
    parser.add_argument(
        "--layout", choices=("kn", "nk", "strided"), help="generated B storage"
    )
    parser.add_argument("--initial", choices=("inplace", "zero", "separate"))
    parser.add_argument(
        "--relu", action="store_true", help="add signed ReLU to generated input"
    )
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--llvm", type=Path, default=ROOT / "llvm/build")
    parser.add_argument(
        "--panel-k", type=int, default=256, help="logical ARef panel width"
    )
    parser.add_argument(
        "--passes",
        default="all",
        help="all, none or comma-separated " + ",".join(OPTIMIZATIONS),
    )
    parser.add_argument("--seed", type=int, default=42)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    input_arguments(parser)
    parser.add_argument(
        "--mode",
        choices=MODES,
        help="default follows the verified ARef schedule",
    )
    # Send only explicit overrides. The target owns the physical defaults
    # and the requested schedule may still need a resource fallback.
    parser.add_argument("--tile-m", type=int)
    parser.add_argument("--tile-n", type=int)
    parser.add_argument("--tile-k", type=int)
    parser.add_argument("--depth", type=int, choices=(1, 2))
    parser.add_argument("--groups", type=int, choices=(1, 2))
    parser.add_argument("--banks", choices=("split", "compact"))
    parser.add_argument(
        "--resident",
        action=argparse.BooleanOptionalAction,
        help="request resident B, default follows ARef reuse analysis",
    )
    parser.add_argument(
        "--queue-limits",
        type=int,
        nargs="+",
        default=[0, 1],
        help="stress simulated FIFO limits, 0 retires only at waits",
    )
    parser.add_argument(
        "--no-host", action="store_true", help="skip native LLVM execution"
    )
    parser.add_argument(
        "--check-passes",
        action="store_true",
        help="also execute each ARef optimization in isolation",
    )
    parser.add_argument(
        "--check-c",
        action="store_true",
        help="run generated C and board self-test with emulated HAL primitives",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="BDLv1-mini reference source ZIP or extracted directory for RV64 build",
    )
    parser.add_argument(
        "--check-bin",
        action="store_true",
        help="interpret the RV64 BIN from startup to UART (requires --reference)",
    )
    device.add_uart_option(parser)
    args = parser.parse_args()
    if args.check_bin and not args.reference:
        parser.error("--check-bin requires --reference")
    if args.no_host and args.check_passes:
        parser.error("--check-passes requires native host execution")
    if min(args.queue_limits) < 0:
        parser.error("queue limits must be nonnegative")
    return args


def compile_kernel(args):
    text = make_input(args)
    options = {
        key: getattr(args, key)
        for key in (
            "mode",
            "tile_m",
            "tile_n",
            "tile_k",
            "depth",
            "groups",
            "banks",
            "resident",
        )
    }
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish only after all selected numerical and machine-code checks pass.
    with tempfile.TemporaryDirectory(prefix=".bdl-", dir=out.parent) as tmp:
        pipeline = Pipeline(tmp, args.build, args.llvm)
        pipeline.optimize(text, args.panel_k, args.passes)
        plan = pipeline.lower(options)
        if args.reference or args.check_c:
            # The board self-test also needs the original tensors, guards
            # and alignment gaps. Reject over-budget images before allocating
            # host data or running a potentially large numerical reference.
            device.selftest_config((pipeline.out / "kernel.c").read_text())
        result = pipeline.validate(
            plan,
            args.seed,
            args.queue_limits,
            not args.no_host,
            args.check_passes,
        )
        if args.check_c:
            result["generated_c"] = check_generated_c(pipeline.out, plan)
        result["toolchain"] = toolchain(
            args.build,
            args.llvm,
            args.reference,
            not args.no_host,
            args.check_c,
            args.check_bin,
        )
        if args.reference:
            with device.bin_interpreter(args.check_bin) as exe:
                result["device"] = device.build(
                    pipeline.out,
                    args.reference,
                    replay=exe,
                    uart_clock_hz=args.uart_clock_hz,
                )
        result["options"] = {
            **options,
            "panel_k": args.panel_k,
            "passes": args.passes,
        }
        result["plan"] = {k: v for k, v in plan.items() if k != "program"}
        result["artifacts"] = {
            path.name: digest(path)
            for path in pipeline.out.iterdir()
            if path.is_file()
        }
        write_json(pipeline.out / "validation.json", result)
        out.mkdir(parents=True, exist_ok=True)
        previous = out / "validation.json"
        if previous.is_file():
            # Remove obsolete generated outputs (e.g. a stale ELF after a
            # simulation-only run) only if the previous digest still matches.
            old = json.loads(previous.read_text()).get("artifacts", {})
            for name in OPTIONAL_OUTPUTS.intersection(old).difference(
                result["artifacts"]
            ):
                path = out / name
                if (
                    not path.is_symlink()
                    and path.is_file()
                    and digest(path) == old[name]
                ):
                    path.unlink()
        for name in (*result["artifacts"], "validation.json"):
            (pipeline.out / name).replace(out / name)
    return result


def main():
    args = parse_args()
    try:
        result = compile_kernel(args)
    except (
        ValueError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as error:
        raise SystemExit(str(error)) from error
    plan = result["plan"]
    print(
        f"PASS {plan['m']}x{plan['n']}x{plan['k']} {plan['mode']} matched={result['matched']} "
        f"host_checks={len(result['host'])} device_built={bool(result['device'])}"
    )
    print(json.dumps(plan["stats"], sort_keys=True))
    print(args.out / "validation.json")


if __name__ == "__main__":
    main()
