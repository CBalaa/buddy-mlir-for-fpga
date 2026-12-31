# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Exercise the public driver and parameter scan without a board SDK."""

import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

EX = Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini"
OPT = Path(os.environ["BUDDY_OPT"]).resolve()
LLVM = Path(os.environ["LLVM_LIBS_DIR"]).resolve().parent


def run(script, out, *args, error=None):
    cmd = [
        sys.executable,
        EX / "tools" / script,
        "--build",
        OPT.parents[1],
        "--llvm",
        LLVM,
        "-o",
        out,
        *args,
    ]
    if error:
        failure = subprocess.run(cmd, capture_output=True, text=True)
        assert failure.returncode != 0 and error in failure.stderr, failure
        return
    subprocess.run(cmd, check=True)


def report(out):
    data = json.loads((out / "validation.json").read_text())
    assert data["device"] is None and not data["board_run"]
    assert data["plan_matches_emitted_program"]
    assert not any(
        (out / f"kernel.{suffix}").exists() for suffix in ("elf", "bin", "dump")
    )
    for name, digest in data["artifacts"].items():
        assert digest == hashlib.sha256((out / name).read_bytes()).hexdigest()
    for name in (
        "input",
        "tile",
        "contract",
        "aref",
        "planned",
        "bdl",
    ):
        assert f"kernel.{name}.mlir" in data["artifacts"]
    assert {"kernel.c", "plan.json"} <= data["artifacts"].keys()
    plan = json.loads((out / "plan.json").read_text())
    assert plan.pop("program") or not data["matched"]
    assert plan == data["plan"]
    assert data["matched"] == plan["m"] * plan["n"]
    for check in data["host"].values():
        assert (
            check["matched"] == data["matched"]
            and check["guards"]
            and check["inputs_unchanged"]
        )
    for simulation in data["simulations_by_queue_limit"].values():
        for key in ("dma_bytes", "mma", "sync"):
            assert simulation.get(key, 0) == plan["stats"][key]
    return data


with tempfile.TemporaryDirectory(prefix="buddy-e2e-") as tmp:
    root = Path(tmp)
    out = root / "out"
    run("bdl.py", out, EX / "gemm/relu.mlir", "--check-c")
    result = report(out)
    assert result["generated_c"] == {
        "guards": True,
        "matched": 65 * 19,
        "emulated_hal": True,
    }
    assert result["host"].keys() == {
        "input",
        "tile",
        "contract",
    }
    assert result["simulations_by_queue_limit"].keys() == {"0", "1"}
    assert (
        result["plan"]["resident"]
        and result["plan"]["relu"]
        and result["plan"]["nk"]
    )
    assert result["plan"]["mode"] == "double-buffer"
    for key, field, default in (
        ("tile_m", "tm", 32),
        ("tile_n", "tn", 32),
        ("tile_k", "tk", 256),
        ("banks", "banks", "split"),
        ("depth", "depth", 2),
        ("groups", "groups", 2),
    ):
        assert result["options"][key] is None
        assert result["plan"][field] == default
    assert result["simulations_by_queue_limit"]["1"]["backpressure"] > 0
    aref_text = (out / "kernel.aref.mlir").read_text()
    assert (
        "aref.with @loader" in aref_text
        and "aref.with @rvm" in aref_text
        and "aref.with @rvv" in aref_text
    )
    assert "bdl.rvv.relu" in (out / "kernel.bdl.mlir").read_text()

    run(
        "bdl.py",
        out,
        EX / "gemm/relu.mlir",
        "--check-bin",
        error="--check-bin requires --reference",
    )
    # A failed recompile must leave a complete previous run available.
    run(
        "bdl.py",
        out,
        EX / "gemm/gemm.mlir",
        "--tile-k",
        "0",
        error="tile dimensions must be positive",
    )
    assert result == report(out)
    # The four staging buffers fit, but adding the unpadded originals
    # overflows the self-test window. Reject before host or device execution.
    run(
        "bdl.py",
        out,
        "--shape",
        "4096",
        "4096",
        "257",
        "--initial",
        "separate",
        "--check-c",
        error="raw and packed buffers exceed 254 MiB",
    )
    assert result == report(out)
    keep = out / "local.notes.mlir"
    keep.write_text("local edit")
    run(
        "bdl.py",
        out,
        EX / "gemm/panels.mlir",
        "--pipeline",
        "serial",
        "--no-host",
    )
    serial = report(out)
    assert serial["host"] == {} and serial["plan"]["mode"] == "serial"
    assert keep.read_text() == "local edit"
    assert (out / "ideal_schedule.json").exists()
    run(
        "bdl.py",
        out,
        EX / "gemm/panels.mlir",
        "--pipeline",
        "both",
        "--no-host",
        "--queue-limits",
        "3",
    )
    scheduled = report(out)
    assert scheduled["plan"]["mode"] == "double-buffer"
    assert serial["result_sha256"] == scheduled["result_sha256"]
    assert scheduled["simulations_by_queue_limit"].keys() == {"3"}

    # An existing direct Contract keeps its producer and non-power-of-two
    # ABI alignment through panelization and ARef lowering.
    direct = root / "direct.mlir"
    raw = (
        (EX / "gemm/gemm.mlir")
        .read_text()
        .replace(
            "module {",
            "module attributes {contract.abi = {args_disjoint = true, args_aligned_bytes = 96 : i64}} {",
        )
    )
    contract = subprocess.check_output(
        [OPT, "--kernel-contract-annotate", "--kernel-contract-verify"],
        input=raw,
        text=True,
    )
    direct.write_text(contract.replace("buddy-neutral", "direct-test"))
    run("bdl.py", out, direct, "--panel-k", "67")
    verified = report(out)
    assert len(verified["host"]) == 3
    assert all(item["alignment"] == 96 for item in verified["host"].values())
    assert not (out / "ideal_schedule.json").exists()
    assert (
        'contract.producer = "direct-test"'
        in (out / "kernel.contract.mlir").read_text()
    )

    # A private buffer with impossible heap alignment must never crash
    # the driver or overwrite the previous successful artifacts.
    excessive = root / "excessive.mlir"
    excessive.write_text(
        (EX / "gemm/panels.mlir")
        .read_text()
        .replace("alignment = 64", f"alignment = {1 << 62}")
    )
    run("bdl.py", out, excessive, error="native host check failed")
    assert report(out) == verified
    run("bdl.py", out, excessive, "--no-host")
    assert report(out)["host"] == {}

    # Execute the original unranked program, including its partial last
    # M block, and compare it with the reconstructed whole-matrix program.
    grid = EX.parents[1] / "tests/KernelContract/Inputs/kernel.contract.mlir"
    run("bdl.py", out, grid, "--check-c")
    launched = report(out)
    assert launched["host"]["input"]["grid_launch"]
    assert launched["host"]["input"]["alignment"] == 64
    assert launched["generated_c"]["matched"] == 196 * 768
    assert "scf.if" in (out / "kernel.grid.host.mlir").read_text()
    assert "scf.if" not in (out / "kernel.tile.mlir").read_text()

    # The regenerated ranked Contract preserves grid provenance but has
    # no program IDs in the ABI and must not be launched multiple times.
    run("bdl.py", out, out / "kernel.contract.mlir")
    assert "grid_launch" not in report(out)["host"]["input"]
    assert not (out / "kernel.grid.host.mlir").exists()

    run(
        "bdl.py",
        out,
        "--shape",
        "17",
        "19",
        "0",
        "--layout",
        "strided",
        "--initial",
        "separate",
        "--relu",
        "--check-c",
        "--mode",
        "merge-ab-drain",
    )
    empty = report(out)
    assert not (out / "kernel.grid.host.mlir").exists()
    assert not empty["plan"]["stats"]["mma"] and empty["plan"]["nk"]
    assert empty["generated_c"]["matched"] == 17 * 19

    # The unused B operand has a logical size of 8 GiB. Keep the host
    # descriptors and guards, but perform no allocation or packing of B.
    run(
        "bdl.py",
        out,
        "--shape",
        "0",
        "1048576",
        "8192",
        "--layout",
        "nk",
        "--initial",
        "separate",
        "--check-c",
    )
    empty = report(out)
    assert empty["plan"]["resources"]["packed_bytes"] == 0
    assert empty["generated_c"]["matched"] == 0 and len(empty["host"]) == 3

    run(
        "sweep.py",
        root,
        "--shape",
        "65",
        "19",
        "257",
        "--mode",
        "double-buffer",
        "--tile-m",
        "32",
        "64",
        "--tile-n",
        "32",
        "64",
        "--banks",
        "split",
        "compact",
        "--resident",
        "true",
        "false",
        "--simulate",
    )
    scan = json.loads((root / "sweep.json").read_text())
    rows = scan["estimates"]
    assert len(rows) == 16 and all(r["simulated"] for r in rows)
    assert (
        scan["distinct_simulations"]
        == scan["distinct_programs"]
        == len({r["program_sha256"] for r in rows})
    )
    assert scan["board_measurements"] == [] and scan["adjusted_candidates"] > 0
    assert scan["metadata"]["kernel"]["k"] == 257
    assert any(r["bank_conflict_pairs"] for r in rows)
    assert min(r["dma_bytes"] for r in rows if r["resident"]) < min(
        r["dma_bytes"] for r in rows if not r["resident"]
    )
    with (root / "sweep.csv").open() as f:
        assert list(csv.DictReader(f)) == [
            {k: str(v) for k, v in r.items()} for r in rows
        ]

    run("stress.py", root, "--limit", "12")
    mutations = json.loads((root / "stress.json").read_text())
    assert mutations["accepted"] > 0 and mutations["rejected"] > 0
    assert mutations["accepted"] + mutations["rejected"] == 8 * 12
    assert mutations["simulations"] == mutations["accepted"] * 3
