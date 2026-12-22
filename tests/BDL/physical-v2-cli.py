# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Exercise opt-in instruction estimates and the staged image handoff."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools")
)
import bdl

BUILD = Path(os.environ["BUDDY_OPT"]).resolve().parents[1]


def read(name):
    return json.loads((out / name).read_text())


def cli(*options, error=None):
    result = subprocess.run(
        [
            sys.executable,
            *args,
            "--shape",
            "33",
            "17",
            "257",
            "--relu",
            *options,
        ],
        capture_output=True,
        text=True,
    )
    if error:
        assert result.returncode and error in result.stderr, result
        return
    assert not result.returncode, result.stderr
    validation = read("validation.json")
    assert ("OFFLINE ESTIMATE V2" in result.stdout) == (
        "physical_v2" in validation
    )
    return validation


def check(validation):
    metrics = read("physical_v2_metrics.json")
    trace = read("physical_v2.json")
    assert metrics == trace["metrics"] == validation["physical_v2"]
    assert metrics["offline_estimate"] and not metrics["board_run"]
    assert metrics["source"] == trace["source"]
    for key in ("dma_bytes", "mma", "sync"):
        assert metrics[key] == validation["plan"]["stats"][key]
    for name in ("physical_v2.json", "physical_v2_metrics.json"):
        assert validation["artifacts"][name] == bdl.digest(out / name)
    if "mapping" in validation:
        ideal = read("ideal_metrics.json")
        assert metrics["ideal_cycles"] == ideal["makespan"]
        assert metrics["mapping_efficiency"] == (
            ideal["makespan"] / metrics["cycles"] if ideal["makespan"] else None
        )
    else:
        assert metrics["ideal_cycles"] is None
        assert metrics["mapping_efficiency"] is None
    return trace


def build(directory, reference, **kwargs):
    # Exercise actual scalar decoding on an empty kernel without a board SDK.
    dump = "0000000080001000 <bdl_program>:\n 1000: 8082 ret\n"
    (directory / "kernel.dump").write_text(dump)
    return {"spm_base": 0xA00000}


with tempfile.TemporaryDirectory(prefix="buddy-physical-v2-") as tmp:
    out = Path(tmp) / "out"
    args = [bdl.__file__, "--build", BUILD, "-o", out, "--no-host"]
    baseline = cli("--timing")
    assert "physical_v2" not in baseline
    enabled = cli("--timing", "--timing-v2")
    assert enabled["result_sha256"] == baseline["result_sha256"]
    assert enabled["mapping"] == baseline["mapping"]
    trace = check(enabled)
    assert trace["source"] == "plan"
    assert trace["instructions"] and trace["buffers"]
    assert trace["metrics"]["counts"]["fence"] > 0

    config = Path(tmp) / "Override.json"
    config.write_text('{"advance_window": 2}')
    configured = check(cli("--physical-machine-v2", config))
    assert configured["machine"]["advance_window"] == 2
    config.write_text('{"advance_window": 0}')
    cli("--physical-machine-v2", config, error="advance_window")
    assert configured == check(read("validation.json"))

    # The two optional outputs participate in the usual digest-based cleanup.
    plain = cli()
    assert "physical_v2" not in plain and "mapping" not in plain
    for name in ("physical_v2.json", "physical_v2_metrics.json"):
        assert not (out / name).exists()
    observed = cli("--timing-v2")
    check(observed)
    assert "mapping" not in observed
    assert observed["plan"] == plain["plan"]
    for name in ("kernel.c", "kernel.bdl.mlir", "plan.json"):
        assert observed["artifacts"][name] == plain["artifacts"][name]

    image_args = [
        *args,
        "--shape",
        "0",
        "32",
        "32",
        "--reference",
        tmp,
        "--timing-v2",
    ]
    with (
        patch.object(sys, "argv", list(map(str, image_args))),
        patch.object(bdl.device, "build", build),
        patch.object(bdl, "toolchain", return_value={}),
        patch.object(
            bdl.physical_machine,
            "simulate",
            wraps=bdl.physical_machine.simulate,
        ) as replay,
    ):
        bdl.compile_kernel(bdl.parse_args())
        assert replay.call_args.kwargs["spm_base"] == 0xA00000
    image = check(read("validation.json"))
    assert image["source"] == "dump"
    assert image["instructions"][0]["pc"] == 0x1000
    assert image["metrics"]["mapping_efficiency"] is None
