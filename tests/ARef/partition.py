# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check channel-aware issuer placement against the final in-order replay."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools")
)
import aref_replay
import gemm

EXAMPLES = Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini"


def check(
    m,
    n,
    k,
    copies,
    matrices,
    *,
    order="nm",
    initial="zero",
    relu=False,
    reuse=True,
    pipeline="both",
    layout="kn",
    vectors=1,
    storers=1,
    check_options=False,
):
    machine = json.loads((EXAMPLES / "machines/ideal.json").read_text())
    for name, count in (
        ("copy", copies),
        ("matrix", matrices),
        ("vector", vectors),
    ):
        machine["resources"][name].update(num_issuers=count, num_units=count)
    machine["resources"]["copy"]["num_storers"] = storers

    source = gemm.source(m, n, k, layout, initial, relu)
    plan = {
        "m": m,
        "n": n,
        "k": k,
        "nk": layout != "kn",
        "init": initial != "zero",
        "relu": relu,
    }
    data = gemm.inputs(plan, 42)
    expected = gemm.reference(plan, *data)

    def run(mode):
        options = (
            f"machine={path} panel-k=32 order={order} pipeline={pipeline} "
            f"reuse={str(reuse).lower()}"
        )
        if mode:
            options += f" partition={mode}"
        result = subprocess.run(
            [
                os.environ["BUDDY_OPT"],
                "--aref-tile-gemm=panel-k=32",
                "--kernel-contract-annotate",
                "--convert-contract-to-aref=" + options,
                "--aref-verify",
                "--aref-simulate=check-functional=true print=true",
            ],
            input=source,
            capture_output=True,
            text=True,
        )
        if mode == "invalid":
            assert result.returncode == 1
            assert "expected legacy or auto issuer partition" in result.stderr
            return
        assert result.returncode == 0, result.stderr
        if initial == "zero" and k == 0:
            assert "aref.with @loader" not in result.stdout
        # Loader and storer have separate logical streams while sharing
        # the same physical copy resource. Keep every channel's owner stable.
        streams = result.stdout.split("aref.with ")[1:]
        stores = 0
        for stream in streams:
            name, body = stream.split("{", 1)
            if name.strip().startswith("@loader"):
                assert "<dma_store>" not in body
            elif name.strip().startswith("@storer"):
                stores += 1
                assert "<dma_load>" not in body
                assert "<dma_store>" in body
        assert 1 <= stores <= storers
        report = json.loads(result.stderr)
        checks = aref_replay.validate(report, plan, data, expected)
        assert checks["matched"] == m * n
        return result.stdout, report["metrics"]["makespan"], checks["counts"]

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "machine.json"
        path.write_text(json.dumps(machine))
        legacy = run("legacy")
        auto = run("auto")
        assert auto[1] <= legacy[1]
        # Broadcast consumers can be regrouped, changing the number of
        # acquire/release operations without changing the payloads.
        for kind in (
            "zero",
            "load_c",
            "load_a",
            "load_b",
            "matmul",
            "relu",
            "store",
        ):
            assert auto[2].get(kind) == legacy[2].get(kind)
        if auto[1] == legacy[1]:
            assert auto[0] == legacy[0]
        if copies == matrices == vectors == 1 or pipeline == "serial":
            assert legacy == auto
        if check_options:
            assert run(None) == legacy
            assert run("auto") == auto
            run("invalid")
        return legacy, auto


# Independent loader pools can improve the one-lane GEMM, where both
# private operands formerly shared a single copy issuer. Matrix issuer
# partitioning remains no slower with a separate storer.
legacy, auto = check(16, 16, 96, 2, 1, check_options=True)
assert auto[1] < legacy[1]
assert auto[0].count("aref.with @loader") == 2
legacy, auto = check(45, 89, 130, 1, 2, order="mn")
assert auto[1] <= legacy[1]
assert auto[0].count("aref.with @rvm") == 2

check(17, 19, 65, 1, 1)
check(64, 64, 96, 2, 2)
check(65, 65, 96, 2, 2, storers=2)
check(35, 65, 70, 1, 2, reuse=False, initial="inplace")
check(33, 34, 31, 2, 2, pipeline="serial")
check(49, 43, 0, 2, 2)
check(49, 43, 0, 2, 2, relu=True)
check(49, 43, 0, 2, 2, initial="separate", relu=True, vectors=2)
for order in ("mn", "nm"):
    legacy, auto = check(
        65,
        65,
        97,
        2,
        2,
        order=order,
        initial="separate",
        layout="nk",
        relu=True,
    )
    counts = auto[2]
    # Three lanes involve two consumer streams. At least one stream reuses a
    # panel via aref.buffer before releasing its token. Lane IDs wrap around.
    shared, private = (
        ("load_a", "load_b") if order == "mn" else ("load_b", "load_a")
    )
    assert counts[shared] == 3 * 4
    assert counts[private] == counts["matmul"] == 9 * 4
