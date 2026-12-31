# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check independent storer reporting, replay and timeline rendering."""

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
import timeline

machine = {
    "resources": {
        "copy": {"num_issuers": 2, "num_storers": 2, "num_units": 1},
        "matrix": {},
        "vector": {},
    }
}
plan = {
    "m": 65,
    "n": 65,
    "k": 129,
    "nk": False,
    "init": False,
    "relu": False,
}
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "machine.json"
    path.write_text(json.dumps(machine))
    result = subprocess.run(
        [
            os.environ["BUDDY_OPT"],
            "--aref-tile-gemm=panel-k=64",
            "--kernel-contract-annotate",
            f"--convert-contract-to-aref=panel-k=64 window=2 machine={path}",
            "--aref-verify",
            "--aref-print-schedule",
            "-o",
            os.devnull,
        ],
        input=gemm.source(plan["m"], plan["n"], plan["k"], initial="zero"),
        text=True,
        capture_output=True,
        check=True,
    )
    report = json.loads(result.stderr)
    tasks = report["tasks"]
    assert not any(task["kind"] == "wait_store" for task in tasks)
    assert all(
        event["kind"]
        in ("reserve", "modify_enter", "publish", "acquire", "release")
        for event in report["states"]
    )
    assert {task["issuer"] for task in tasks if task["kind"] == "store"} == {
        2,
        3,
    }
    assert report["machine"]["resources"]["copy"]["num_units"] == 1
    assert report["metrics"]["task_count"] == len(tasks)
    data = gemm.inputs(plan, 42)
    checks = aref_replay.validate(
        report, plan, data, gemm.reference(plan, *data)
    )
    assert checks["matched"] == plan["m"] * plan["n"]
    page = Path(tmp) / "timeline.html"
    timeline.render(report, page, "Independent storer")
    payload = page.read_text().split('id="data">')[1].split("</script>")[0]
    assert json.loads(payload)["machine"] == report["machine"]
