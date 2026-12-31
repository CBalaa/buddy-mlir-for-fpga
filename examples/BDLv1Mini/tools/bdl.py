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

import aref_replay
import device
import gemm
import host
import mapping
import numpy as np
import physical_machine
import physical_timing
import timeline
from simulator import Machine

ROOT = Path(__file__).resolve().parents[3]
MODES = ("serial", "double-buffer", "merge-ab-drain")
PIPELINES = ("serial", "intra", "inter", "both")
OPTIONAL_OUTPUTS = {
    "sw_pipeline_candidates.json",
    "ideal_schedule.json",
    "ideal_metrics.json",
    "physical_schedule.json",
    "physical_metrics.json",
    "physical_v2.json",
    "physical_v2_metrics.json",
    "mapping.json",
    "task_graph.json",
    "ideal_timeline.html",
    "physical_timeline.html",
    "kernel.bin",
    "kernel.elf",
    "kernel.dump",
    "kernel.grid.host.mlir",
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


def options_string(options, name="bdl-plan"):
    params = " ".join(
        f"{name.replace('_', '-')}={str(value).lower()}"
        for name, value in options.items()
        if value is not None
    )
    return f"--{name}={params}" if params else f"--{name}"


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

    def optimize(self, text, panel_k, emit_default_aref=True):
        self.panel_k = panel_k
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
        if emit_default_aref:
            self.run(
                "kernel.contract.mlir",
                "kernel.aref.mlir",
                f"--convert-contract-to-aref=panel-k={panel_k}",
                "--aref-verify",
            )

    def schedule(
        self,
        pipeline,
        order="nm",
        tile_m=32,
        tile_n=32,
        depth=2,
        window=4,
        reuse=True,
        machine=None,
        partition="legacy",
        combine=False,
        sw_pipeline=False,
    ):
        options = {
            "pipeline": pipeline,
            "order": order,
            "tile_m": tile_m,
            "tile_n": tile_n,
            "panel_k": getattr(self, "panel_k", 256),
            "depth": depth,
            "window": window,
            "reuse": reuse,
        }
        if partition != "legacy":
            options["partition"] = partition
        flag = options_string(options, "convert-contract-to-aref")
        if machine is not None:
            # Keep case-sensitive paths out of options_string's enum folding.
            flag += f' machine="{machine}"'
        transforms = []
        if sw_pipeline:
            transforms.append("--aref-sw-pipeline")
        if combine:
            transforms.append("--aref-combine")
        return self.run(
            "kernel.contract.mlir",
            "kernel.aref.mlir",
            flag,
            *transforms,
            "--aref-verify",
            "--aref-print-schedule",
            report=True,
        )

    def lower(self, options, scheduled=False, sw_pipeline="off", machine=None):
        plan_pass = "bdl-map" if scheduled else "bdl-plan"
        searched = sw_pipeline == "auto"
        if sw_pipeline == "auto":
            candidates = []
            for mode in ("off", "early", "middle", "late"):
                candidate = self.run(
                    "kernel.aref.mlir",
                    os.devnull,
                    options_string({**options, "sw_pipeline": mode}, plan_pass),
                    "--bdl-plan-verify",
                    "--bdl-print-plan",
                    report=True,
                )
                cycles = physical_machine.simulate(candidate, machine)[
                    "metrics"
                ]["cycles"]
                candidates.append({"mode": mode, "estimated_cycles": cycles})
            sw_pipeline = min(
                candidates, key=lambda row: row["estimated_cycles"]
            )["mode"]
            write_json(
                self.out / "sw_pipeline_candidates.json",
                {
                    "offline_estimate": True,
                    "board_run": False,
                    "selected": sw_pipeline,
                    "candidates": candidates,
                },
            )
        if searched or sw_pipeline != "off":
            options["sw_pipeline"] = sw_pipeline
        before = self.run(
            "kernel.aref.mlir",
            "kernel.planned.mlir",
            options_string(options, plan_pass),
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

    def timing(self, ideal, plan, config):
        physical = physical_timing.simulate(plan, config)
        projection = mapping.analyze(ideal, physical, plan)
        if projection["reason"] == "useful work mismatch":
            raise ValueError("ARef and BDL disagree about valid GEMM work")
        for key in ("dma_bytes", "mma", "sync"):
            if physical["metrics"][key] != plan["stats"][key]:
                raise ValueError(f"BDL timing count mismatch for {key}")
        # The graph excludes all assignments and cycle estimates. Keep the
        # chunk IDs because the join between successive chunks is implicit.
        placement = {
            "unit",
            "issuer",
            "dispatch",
            "issue",
            "start",
            "end",
            "sequence",
        }
        graph = {
            key: value
            for key, value in ideal.items()
            if key not in ("tasks", "states", "machine", "metrics")
        }
        graph["tasks"] = [
            {k: v for k, v in task.items() if k not in placement}
            for task in ideal["tasks"]
        ]
        write_json(self.out / "task_graph.json", graph)
        write_json(self.out / "mapping.json", projection)
        for name, trace, title in (
            ("ideal", ideal, "ARef 理想机器"),
            ("physical", physical, "BDLv1-mini 物理映射"),
        ):
            write_json(self.out / f"{name}_schedule.json", trace)
            write_json(self.out / f"{name}_metrics.json", trace["metrics"])
            timeline.render(trace, self.out / f"{name}_timeline.html", title)
        return {k: v for k, v in projection.items() if k != "projection"}

    def timing_v2(self, ideal, plan, config, image):
        # Only a device build can supply the real control flow and relocated
        # addresses. Never pick up a dump from an earlier output directory.
        options = {}
        if image is not None:
            options.update(
                dump=self.out / "kernel.dump", spm_base=image["spm_base"]
            )
        trace = physical_machine.simulate(plan, config, **options)
        metrics = trace["metrics"]
        # A plain --bdl-plan build has no ideal schedule. Enabling observation
        # alone must not switch lowering to --bdl-map.
        logical = ideal["metrics"]["makespan"] if ideal is not None else None
        cycles = metrics["cycles"]
        metrics.update(
            offline_estimate=True,
            board_run=False,
            source=trace["source"],
            ideal_cycles=logical,
            mapping_efficiency=logical / cycles if logical and cycles else None,
        )
        # Stream the per-instruction trace to avoid a second copy in memory.
        with (self.out / "physical_v2.json").open("w") as output:
            json.dump(trace, output, separators=(",", ":"))
            output.write("\n")
        write_json(self.out / "physical_v2_metrics.json", metrics)
        return metrics

    def validate(self, plan, seed, limits, run_host, ideal=None):
        data = gemm.inputs(plan, seed)
        expected = gemm.reference(plan, *data)
        replay = {}
        if ideal is not None:
            replay["aref_replay"] = aref_replay.validate(
                ideal, plan, data, expected
            )
        else:
            self.run(
                "kernel.aref.mlir",
                os.devnull,
                "--aref-verify",
                "--aref-simulate",
            )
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
            for name, path in (
                ("input", src),
                ("tile", "kernel.tile.mlir"),
                ("contract", "kernel.contract.mlir"),
            ):
                hosts[name] = host.validate(
                    self.llvm, self.out / path, plan, data, expected, **abi
                )
            if src == "kernel.grid.host.mlir":
                hosts["input"]["grid_launch"] = True
        return {
            **replay,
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
    parser.add_argument("--seed", type=int, default=42)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    input_arguments(parser)
    parser.add_argument(
        "--pipeline",
        choices=PIPELINES,
        help="schedule ARef, map to BDL and report both offline timelines",
    )
    parser.add_argument(
        "--timing",
        action="store_true",
        help="enable timing reports (defaults to --pipeline both, uses V2 for panel overlap)",
    )
    parser.add_argument(
        "--timing-v2",
        action="store_true",
        help="observe the plan or RV64 dump, add --pipeline for ideal timing",
    )
    parser.add_argument(
        "--physical-machine-v2",
        type=Path,
        metavar="JSON",
        help="offline instruction timing overrides (implies --timing-v2)",
    )
    parser.add_argument(
        "--order",
        choices=("nm", "mn", "auto"),
        help="logical outer-to-inner traversal, auto favors more input reuse",
    )
    parser.add_argument("--logical-tile-m", type=int)
    parser.add_argument("--logical-tile-n", type=int)
    parser.add_argument(
        "--logical-depth", type=int, help="logical input generations per output"
    )
    parser.add_argument(
        "--tile-window", type=int, help="number of concurrently active outputs"
    )
    parser.add_argument(
        "--reuse",
        action=argparse.BooleanOptionalAction,
        help="share invariant logical input transfers across consumers",
    )
    parser.add_argument("--ideal-machine", type=Path, help="ARef resource JSON")
    parser.add_argument(
        "--partition",
        choices=("legacy", "auto"),
        default="legacy",
        help="assign logical issuer streams with legacy placement or verified search",
    )
    parser.add_argument(
        "--aref-combine",
        action="store_true",
        help="combine compatible private A/B synchronization channels",
    )
    parser.add_argument(
        "--aref-sw-pipeline",
        action="store_true",
        help="overlap supported structured ARef output-tile loops",
    )
    parser.add_argument(
        "--sw-pipeline",
        choices=("off", "early", "middle", "late", "auto"),
        default="off",
        help="select physical input and writeback overlap",
    )
    parser.add_argument(
        "--physical-machine", type=Path, help="offline BDL timing JSON"
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        help="default follows the verified ARef schedule",
    )
    # Send only explicit overrides. The target owns the physical defaults
    # and the requested schedule may still need a resource fallback.
    parser.add_argument(
        "--event-consumer",
        choices=("rvm", "rvv"),
        help="issue Event waits on RVM (default) or RVV (cross-tile double-buffer GEMM)",
    )
    parser.add_argument("--column-tail", action="store_true")
    parser.add_argument("--hoist-zero-slice", action="store_true")
    parser.add_argument(
        "--join-c-product",
        action="store_true",
        help="wait once on E3 for C DMA and RVM product stores (panel overlap)",
    )
    parser.add_argument(
        "--gemm-schedule",
        choices=("auto", "legacy"),
        help="select the BDLv1-mini target schedule (defaults to auto)",
    )
    parser.add_argument(
        "--panel-pipeline",
        choices=("off", "overlap"),
        help="override automatic cross-panel scheduling using RVV waits",
    )
    parser.add_argument(
        "--early-event-arrive",
        action="store_true",
        help="publish panel arrivals or move non-final RVV input drains to the last load",
    )
    parser.add_argument(
        "--reuse-b-registers",
        action="store_true",
        help="alternate K order and carry B between row tiles (panel overlap)",
    )
    parser.add_argument(
        "--wait-placement",
        choices=("original", "early-input", "late-write", "edges"),
        help="place single-panel cross-tile input and writeback waits",
    )
    parser.add_argument(
        "--defer-drain",
        action="store_true",
        default=None,
        help="defer the E2 handshake to the next tile (single-panel RVV events)",
    )
    for name, action in (
        ("drain", "acknowledge the previous matrix drain"),
        ("prefetch", "submit the next tile's input transfers"),
        ("writeback", "submit the previous tile's output transfer"),
        ("writeback-wait", "acknowledge the transfer from two tiles back"),
    ):
        parser.add_argument(
            f"--{name}-at",
            type=int,
            help=f"{action} after this many MMAs of the current tile",
        )
    parser.add_argument("--input-stages", type=int, choices=(2, 3))
    parser.add_argument("--acc-groups", type=int, choices=(1, 2))
    parser.add_argument("--interleave-cd", action="store_true", default=None)
    parser.add_argument(
        "--last-use",
        action="store_true",
        default=None,
        help="reload each M register immediately after its last reader",
    )
    parser.add_argument(
        "--acc-handoff",
        type=int,
        help="issue this many MMAs before the preceding tile's E2 arrival",
    )
    parser.add_argument(
        "--pin-first-a",
        action="store_true",
        default=None,
        help="preserve A[0] across N stripes with a dedicated SPM slot",
    )
    parser.add_argument(
        "--direct-cd",
        action="store_true",
        default=None,
        help="transfer whole C/D tiles using row-major DDR descriptors",
    )
    parser.add_argument("--input-events", choices=("split", "merged"))
    parser.add_argument("--tile-m", type=int)
    parser.add_argument("--tile-n", type=int)
    parser.add_argument("--tile-k", type=int)
    parser.add_argument("--depth", type=int, choices=(1, 2))
    parser.add_argument("--groups", type=int, choices=(1, 2))
    parser.add_argument("--banks", choices=("split", "compact", "colored"))
    parser.add_argument(
        "--resident",
        action=argparse.BooleanOptionalAction,
        help="request physical B (nm) or A (mn) residency",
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
    if args.physical_machine_v2 is not None:
        args.timing_v2 = True
    if args.check_bin and not args.reference:
        parser.error("--check-bin requires --reference")
    if min(args.queue_limits) < 0:
        parser.error("queue limits must be nonnegative")
    if (
        args.column_tail or args.reuse_b_registers
    ) and args.panel_pipeline != "overlap":
        parser.error("column tail and B reuse require --panel-pipeline=overlap")
    if args.join_c_product and args.panel_pipeline != "overlap":
        parser.error("--join-c-product requires --panel-pipeline=overlap")
    if args.panel_pipeline == "overlap":
        if args.sw_pipeline != "off":
            parser.error(
                "--panel-pipeline=overlap conflicts with --sw-pipeline"
            )
        if args.physical_machine is not None:
            parser.error("panel overlap requires --physical-machine-v2")
        if args.timing:
            args.timing_v2 = True
    if args.sw_pipeline != "off" and any(
        getattr(args, key) is not None
        for key in (
            "drain_at",
            "prefetch_at",
            "writeback_at",
            "writeback_wait_at",
            "input_stages",
            "acc_groups",
            "interleave_cd",
            "input_events",
            "pin_first_a",
            "direct_cd",
            "last_use",
            "acc_handoff",
        )
    ):
        parser.error(
            "--sw-pipeline conflicts with independent transfer positions"
        )
    for key in (
        "logical_tile_m",
        "logical_tile_n",
        "logical_depth",
        "tile_window",
    ):
        value = getattr(args, key)
        if value is not None and value <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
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
            "event_consumer",
            "wait_placement",
            "defer_drain",
            "drain_at",
            "prefetch_at",
            "writeback_at",
            "writeback_wait_at",
            "input_stages",
            "acc_groups",
            "interleave_cd",
            "last_use",
            "pin_first_a",
            "direct_cd",
            "acc_handoff",
            "input_events",
            "gemm_schedule",
        )
    }
    for key in (
        "early_event_arrive",
        "column_tail",
        "reuse_b_registers",
        "hoist_zero_slice",
    ):
        if getattr(args, key):
            options[key] = True
    if args.panel_pipeline is not None:
        options["panel_pipeline"] = args.panel_pipeline
        if args.join_c_product:
            options["join_c_product"] = True
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish only after all selected numerical and machine-code checks pass.
    with tempfile.TemporaryDirectory(prefix=".bdl-", dir=out.parent) as tmp:
        pipeline = Pipeline(tmp, args.build, args.llvm)
        want_schedule = (
            args.timing
            or args.panel_pipeline == "overlap"
            or args.partition != "legacy"
            or args.aref_combine
            or args.aref_sw_pipeline
        ) or any(
            value is not None
            for value in (
                args.pipeline,
                args.order,
                args.logical_tile_m,
                args.logical_tile_n,
                args.logical_depth,
                args.tile_window,
                args.reuse,
                args.ideal_machine,
                args.physical_machine,
            )
        )
        pipeline.optimize(
            text, args.panel_k, emit_default_aref=not want_schedule
        )
        ideal = None
        if want_schedule:
            ideal = pipeline.schedule(
                args.pipeline or "both",
                args.order or "nm",
                args.logical_tile_m or 32,
                args.logical_tile_n or 32,
                args.logical_depth or 2,
                args.tile_window or 4,
                args.reuse is not False,
                args.ideal_machine,
                args.partition,
                args.aref_combine,
                args.aref_sw_pipeline,
            )
        plan = pipeline.lower(
            options,
            scheduled=ideal is not None,
            sw_pipeline=args.sw_pipeline,
            machine=args.physical_machine_v2,
        )
        if plan.get("panel_pipeline") == "overlap":
            if args.physical_machine is not None:
                raise ValueError("panel overlap requires --physical-machine-v2")
            if args.timing:
                args.timing_v2 = True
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
            ideal=ideal,
        )
        if ideal is not None:
            if plan.get("panel_pipeline") == "overlap":
                # The V1 estimator models a single-panel drain. Use V2 for
                # optional physical timing and retain the logical trace.
                write_json(pipeline.out / "ideal_schedule.json", ideal)
                write_json(
                    pipeline.out / "ideal_metrics.json", ideal["metrics"]
                )
            else:
                result["mapping"] = pipeline.timing(
                    ideal, plan, args.physical_machine
                )
            options["aref"] = {
                k: ideal[k]
                for k in (
                    "pipeline",
                    "order",
                    "tile_m",
                    "tile_n",
                    "depth",
                    "window",
                    "reuse",
                )
            }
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
        if args.timing_v2:
            result["physical_v2"] = pipeline.timing_v2(
                ideal, plan, args.physical_machine_v2, result["device"]
            )
        result["options"] = {
            **options,
            "panel_k": args.panel_k,
            "partition": args.partition,
            "aref_combine": args.aref_combine,
            "aref_sw_pipeline": args.aref_sw_pipeline,
            "sw_pipeline_requested": args.sw_pipeline,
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
    if "mapping" in result:
        report = result["mapping"]
        print(
            f"OFFLINE ESTIMATE {report['pipeline']} -> {report['actual']}: "
            f"ideal={report['ideal_cycles']} physical={report['physical_cycles']} "
            f"efficiency={report['efficiency']} {report['reason']}"
        )
    if "physical_v2" in result:
        report = result["physical_v2"]
        print(
            f"OFFLINE ESTIMATE V2 {report['source']} "
            f"ideal={report['ideal_cycles']} physical={report['cycles']} "
            f"efficiency={report['mapping_efficiency']}"
        )
    print(args.out / "validation.json")


if __name__ == "__main__":
    main()
