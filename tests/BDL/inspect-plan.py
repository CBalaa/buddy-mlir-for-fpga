# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Compare the bounded viewer with independently expanded BDL instructions."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples/BDLv1Mini/tools")
)
import gemm
import inspect_plan as viewer
from simulator import expand


def compile_plan(m, n, k, options, relu=False):
    run = subprocess.run(
        [
            os.environ["BUDDY_OPT"],
            "--aref-tile-gemm",
            "--kernel-contract-annotate",
            "--convert-contract-to-aref",
            "--aref-optimize",
            f"--bdl-plan={options}",
            "--bdl-emit",
            "--bdl-verify",
            "--bdl-print-plan",
            "-o",
            os.devnull,
        ],
        text=True,
        input=gemm.source(m, n, k, relu=relu),
        capture_output=True,
        check=True,
    )
    return json.loads(run.stderr)


def check(p, m=0, n=0):
    rows = list(viewer.window(p, m, n, 0, 32))
    expected = [
        (ins, off)
        for ins, off in expand(p["program"])
        if not (m and ins["first"] and ins["op"] == "dma.load")
    ]
    assert len(rows) == len(expected)
    for seq, (row, (ins, offset)) in enumerate(zip(rows, expected)):
        assert (
            row.seq == seq
            and row.op == ins["op"]
            and p["program"][row.pc] is ins
        )
        if ins["op"] == "dma.load" and ins["role"] in ("A", "B"):
            coord = m if ins["role"] == "A" else n
            assert f"[{coord},{offset + ins['panel']}]" in row.args
    for k in range(p["resources"]["k_panels"]):
        selection = [r for r in rows if r.panel in ("seed", "out", f"K{k}")]
        assert selection == list(viewer.window(p, m, n, k, 1))
    return list(viewer.trace(rows, expand=False))


for mode in ("serial", "double-buffer", "merge-ab-drain"):
    p = compile_plan(49, 41, 2305, f"mode={mode} banks=compact")
    text = "\n".join(check(p, 1, 1))
    assert "A[1,9]" in text and "D[1,1]" in text
    assert ("merged drain" in text) == (mode == "merge-ab-drain")
    assert ("A1 @" in text) == (mode != "serial")
    assert "steady[3]" in text and "epilogue" in text

p = compile_plan(65, 19, 257, "resident=true", relu=True)
first, second = "\n".join(check(p)), "\n".join(check(p, 1))
assert "B[0,1]" in first and "event.wait E0 count=2" in first
assert "dma.load desc1" not in second and "event.wait E0 count=1" in second
assert (
    second.index("rvv.relu")
    < second.index("rvv.fence")
    < second.index("dma.store")
)
assert not check(compile_plan(0, 19, 66, "mode=serial"))
assert "rvm.store" in "\n".join(check(compile_plan(17, 19, 0, "mode=serial")))

# 122880 panels, 61439 steady pairs. Reach the last pair without expanding K.
p = compile_plan(32, 32, 3932160, "tile-m=16 tile-n=16 tile-k=32")
with tempfile.TemporaryDirectory() as work:
    path = Path(work) / "plan.json"
    html = path.with_suffix(".html")
    path.write_text(json.dumps(p))
    cmd = [
        sys.executable,
        viewer.__file__,
        path,
        "--panel",
        "122877",
        "--count",
        "2",
    ]
    text = subprocess.check_output(
        [*cmd, "--expand", "--html", html], text=True
    )
    assert (
        "A[0,122878]" in text
        and "steady[61438]" in text
        and "outside panel window" in text
    )
    assert "rvm.mma Acc8 += M0 * M1" in text and len(text.splitlines()) < 100
    page = html.read_text()
    assert (
        "<details" in page
        and 'type="checkbox"' in page
        and "<script" not in page
    )
    assert len(page) < 24000
    for option in (
        ("--m-tile", "2"),
        ("--panel", "122880"),
        ("--count", "33"),
        ("--html", path),
    ):
        assert (
            subprocess.run([*cmd, *option], capture_output=True).returncode == 2
        )
