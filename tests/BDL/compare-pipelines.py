# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Exercise all four policies with one numerical input and offline timing."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools")
)
import compare


def read(path):
    return json.loads(path.read_text())


def payload(path):
    text = path.read_text(encoding="utf-8")
    assert "离线模型估算" in text
    return json.loads(text.split('id="data">', 1)[1].split("</script>", 1)[0])


def check_overlap(tasks, name, layer):
    # Check actual execution intervals, rather than relying on the policy
    # labels or dispatch timestamps of operations that may still be waiting.
    matmuls = [t for t in tasks if t["kind"] in ("matmul", "rvm.mma")]
    loads = [
        t
        for t in tasks
        if t["kind"] in ("load_a", "load_b")
        or (t["kind"] == "dma.load" and t["role"] in ("A", "B"))
    ]
    overlaps = set()
    for load in loads:
        for dot in matmuls:
            if load["end"] <= dot["start"] or dot["end"] <= load["start"]:
                continue
            if (load["m"], load["n"]) == (dot["m"], dot["n"]):
                assert load["panel"] > dot["panel"]
                overlaps.add("intra")
            else:
                overlaps.add("inter")
    expected = {
        "serial": set(),
        "intra": {"intra"},
        "inter": {"inter"},
        "both": {"intra", "inter"},
    }[name]
    if layer == "ideal" and name == "intra":
        # A single ACC context limits matrix ownership. Its independent input
        # channels can prefetch the next output as soon as their slots empty.
        expected = {"intra", "inter"}
    assert overlaps == expected, (name, layer, overlaps)
    for kinds in (("relu", "rvv.relu"), ("store", "dma.store")):
        post_overlap = any(
            post["start"] < dot["end"]
            and dot["start"] < post["end"]
            and (post["m"], post["n"]) != (dot["m"], dot["n"])
            for post in tasks
            if post["kind"] in kinds
            for dot in matmuls
        )
        expected = name in ("inter", "both")
        if layer == "ideal" and kinds[0] == "store":
            # RVV releases ACC independently of the D -> DDR writeback.
            # Even one output context can compute while its prior D is stored.
            expected = True
        assert post_overlap == expected, (name, layer, kinds)


with tempfile.TemporaryDirectory(prefix="buddy-compare-") as tmp:
    out = Path(tmp)
    subprocess.run(
        [
            sys.executable,
            Path(compare.__file__),
            "--build",
            Path(os.environ["BUDDY_OPT"]).resolve().parents[1],
            "--llvm",
            Path(os.environ["LLVM_LIBS_DIR"]).resolve().parent,
            "--shape",
            "64",
            "64",
            "768",
            "--relu",
            "--seed",
            "137",
            "--no-host",
            "--no-reuse",
            "--no-resident",
            "-o",
            out,
        ],
        check=True,
    )
    report = read(out / "comparison.json")
    assert report["offline_estimate"] and not report["board_run"]
    assert report["matched"] == 64 * 64 and report["seed"] == 137
    assert report["kernel"]["relu"]
    rows = report["rows"]
    names = ["serial", "intra", "inter", "both"]
    assert [r["pipeline"] for r in rows] == names
    assert [r["actual"] for r in rows] == names
    assert payload(out / "comparison.html") == [
        {**row, "path": "./" + row["pipeline"]} for row in rows
    ]
    for row in rows:
        path = out / row["path"]
        validation = read(path / "validation.json")
        assert report["result_sha256"] == validation["result_sha256"]
        assert (
            report["input_sha256"]
            == hashlib.sha256(
                (path / "kernel.input.mlir").read_bytes()
            ).hexdigest()
        )
        mapping = read(path / "mapping.json")
        assert (
            mapping["comparable"] and mapping["efficiency"] == row["efficiency"]
        )
        assert (
            row["efficiency"]
            == row["ideal"]["makespan"] / row["physical"]["makespan"]
        )
        for kind in ("ideal", "physical"):
            trace = read(path / f"{kind}_schedule.json")
            assert trace["metrics"] == row[kind]
            assert trace["tasks"] and trace["states"]
            check_overlap(trace["tasks"], row["pipeline"], kind)
            assert (
                trace["metrics"]
                == payload(path / f"{kind}_timeline.html")["metrics"]
            )
            assert set(trace["metrics"]["utilization"]) >= {
                "matrix",
                "vector",
                "copy",
            }

    # Reject superficially successful runs with a different numerical result.
    different = out / "both" / "validation.json"
    invalid = read(different)
    invalid["result_sha256"] = "0" * 64
    different.write_text(json.dumps(invalid))
    try:
        compare.summarize(out)
    except ValueError as error:
        assert "result_sha256 differs" in str(error)
    else:
        raise AssertionError("accepted an inconsistent result hash")
