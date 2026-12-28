# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check opt-in ARef and physical scheduling through the public driver."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

EX = Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini"
BUILD = Path(os.environ["BUDDY_OPT"]).resolve().parents[1]
LLVM = Path(os.environ["LLVM_LIBS_DIR"]).resolve().parent
SEARCH = "sw_pipeline_candidates.json"


def run(shape, *options, host=False, error=None):
    result = subprocess.run(
        [
            sys.executable,
            EX / "tools/bdl.py",
            "--build",
            BUILD,
            "--llvm",
            LLVM,
            "-o",
            out,
            "--shape",
            *map(str, shape),
            "--timing-v2",
            "--queue-limits",
            "0",
            "1",
            "3",
            "--check-c",
            *([] if host else ["--no-host"]),
            *options,
        ],
        capture_output=True,
        text=True,
    )
    if error:
        assert result.returncode and error in result.stderr, result
        return
    assert not result.returncode, result.stderr
    data = json.loads((out / "validation.json").read_text())
    matched = shape[0] * shape[1]
    assert data["matched"] == data["generated_c"]["matched"] == matched
    assert data["generated_c"]["guards"]
    assert data["simulations_by_queue_limit"].keys() == {"0", "1", "3"}
    if host:
        assert data["host"].keys() == {"input", "tile", "contract"}
        for check in data["host"].values():
            assert check["matched"] == matched and check["guards"]
            assert check["inputs_unchanged"]
    if "mapping" in data:
        assert data["aref_replay"]["matched"] == matched
    if data["options"]["sw_pipeline_requested"] == "auto":
        assert SEARCH in data["artifacts"]
        search = json.loads((out / SEARCH).read_text())
        assert search["offline_estimate"] and not search["board_run"]
        candidates = search["candidates"]
        assert [row["mode"] for row in candidates] == [
            "off",
            "early",
            "middle",
            "late",
        ]
        best = min(candidates, key=lambda row: row["estimated_cycles"])
        assert search["selected"] == best["mode"]
        assert data["physical_v2"]["cycles"] == best["estimated_cycles"]
    else:
        assert SEARCH not in data["artifacts"] and not (out / SEARCH).exists()
    return data


with tempfile.TemporaryDirectory(prefix="buddy-aref-opts-") as tmp:
    out = Path(tmp) / "out"
    # Physical search alone must preserve the unscheduled bdl-plan path.
    shape = (17, 19, 65)
    tile = ("--panel-k", "64", "--tile-k", "64")
    plain = run(shape, *tile)
    searched = run(shape, *tile, "--sw-pipeline", "auto")
    explicit = run(
        shape, *tile, "--partition", "legacy", "--sw-pipeline", "off"
    )
    assert plain["artifacts"] == explicit["artifacts"]
    assert all("mapping" not in data for data in (plain, searched, explicit))
    assert plain["result_sha256"] == searched["result_sha256"]
    assert (
        plain["artifacts"]["kernel.aref.mlir"]
        == searched["artifacts"]["kernel.aref.mlir"]
    )
    assert plain["artifacts"]["kernel.c"] != searched["artifacts"]["kernel.c"]

    # Requesting a logical optimization selects the scheduled path with the
    # default both policy, including when that particular pass is a no-op.
    for logical in (
        ("--aref-combine",),
        ("--aref-sw-pipeline",),
        ("--partition", "auto"),
    ):
        implicit = run(shape, *tile, *logical)
        explicit = run(shape, *tile, *logical, "--pipeline", "both")
        assert implicit["artifacts"] == explicit["artifacts"]
        assert implicit["result_sha256"] == plain["result_sha256"]
        assert implicit["mapping"]["pipeline"] == "both"

    # Exercise the private A/B bundle and physical prefetch independently
    # and together. The tail is one element wide along K.
    args = (
        *tile,
        "--pipeline",
        "intra",
        "--layout",
        "strided",
        "--initial",
        "separate",
        "--relu",
        "--logical-depth",
        "3",
        "--tile-window",
        "2",
    )
    baseline = run(shape, *args, host=True)
    combined = run(shape, *args, "--aref-combine")
    assert 'aref.role = "AB"' in (out / "kernel.aref.mlir").read_text()
    assert (
        combined["aref_replay"]["tasks"] == baseline["aref_replay"]["tasks"] - 8
    )
    assert (
        combined["artifacts"]["kernel.c"] == baseline["artifacts"]["kernel.c"]
    )
    all_opts = (
        "--partition",
        "auto",
        "--aref-sw-pipeline",
        "--aref-combine",
        "--sw-pipeline",
        "auto",
    )
    optimized = run(shape, *args, *all_opts, host=True)
    assert optimized["aref_replay"] == combined["aref_replay"]
    assert (
        optimized["physical_v2"]["cycles"] < baseline["physical_v2"]["cycles"]
    )
    assert (
        optimized["artifacts"]["kernel.c"] != baseline["artifacts"]["kernel.c"]
    )
    for data in (combined, optimized):
        assert data["result_sha256"] == baseline["result_sha256"]

    # A single-lane private pair can use both copy issuers.
    machine = json.loads((EX / "machines/ideal.json").read_text())
    machine["resources"]["copy"].update(num_issuers=2, num_units=2)
    config = Path(tmp) / "TwoCopies.json"
    config.write_text(json.dumps(machine))
    args = (
        "--ideal-machine",
        config,
        "--pipeline",
        "both",
        "--initial",
        "zero",
        "--panel-k",
        "32",
        "--tile-k",
        "32",
    )
    legacy = run((16, 16, 96), *args)
    auto = run((16, 16, 96), *args, "--partition", "auto")
    assert auto["mapping"]["ideal_cycles"] < legacy["mapping"]["ideal_cycles"]
    assert auto["result_sha256"] == legacy["result_sha256"]

    # The first physical panel has 2x2x2 MMAs. Choose the midpoint for
    # previous-tile writeback even when both output dimensions have tails.
    middle = run(
        (33, 35, 65),
        *tile,
        "--pipeline",
        "both",
        "--layout",
        "nk",
        "--sw-pipeline",
        "middle",
        "--no-reuse",
        host=True,
    )
    assert middle["plan"]["retire_at"] == 4

    # Empty work or an empty reduction gives the same score for all modes.
    for shape in ((0, 17, 65), (17, 0, 65), (17, 19, 0)):
        data = run(shape, "--layout", "nk", "--initial", "inplace", *all_opts)
        assert data["aref_replay"]["counts"].get("matmul", 0) == 0
        assert json.loads((out / SEARCH).read_text())["selected"] == "off"
    run(
        (17, 19, 65),
        "--sw-pipeline",
        "auto",
        "--drain-at",
        "1",
        error="conflicts with independent transfer positions",
    )
