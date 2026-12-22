# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Round-trip standalone HTML payloads, including truncated and empty traces."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples/BDLv1Mini/tools")
)
import timeline


def read(path):
    text = path.read_text(encoding="utf-8")
    assert "离线模型估算" in text and "未上板测量" in text
    assert "<script src=" not in text and "<link " not in text
    assert "<img" not in text
    assert text.count("</script>") == 2
    body = text.split('id="data">', 1)[1].split("</script>", 1)[0]
    return json.loads(body)


hazard = "</script><img src=x onerror='void 0'>"
report = {
    "machine": {"name": hazard},
    "tasks": [],
    "states": [],
    "metrics": {"makespan": 0, "utilization": {"copy": 0}},
}
with tempfile.TemporaryDirectory() as tmp:
    page = Path(tmp) / "test.html"
    timeline.render(report, page, hazard)
    empty = read(page)
    assert empty["tasks"] == [] and not empty["tasks_truncated"]
    assert empty["machine"] == report["machine"]
    report["metrics"]["makespan"] = 125
    report["metrics"]["utilization"]["copy"] = 0.8
    for i, state in enumerate(("Producing", "Full", "Consuming", "Empty")):
        kind = ("reserve", "publish", "acquire", "release")[i]
        task = {
            "id": i,
            "kind": kind,
            "resource": "",
            "unit": 0,
            "dispatch": i * 40,
            "issue": i * 40,
            "start": i * 40,
            "end": i * 40,
            "m": 1,
            "n": 2,
            "panel": 3,
            "deps": [i - 1] if i else [],
        }
        report["tasks"].append(task)
        report["states"].append(
            dict(
                task,
                buffer="AB",
                generation=0,
                time=task["end"],
                state=state,
                readers=1,
            )
        )
    timeline.render(report, page, "理想")
    full = read(page)
    assert full["tasks"] == report["tasks"]
    assert full["states"] == report["states"]
    timeline._PREVIEW = 2
    timeline.render(report, page, "理想")
    bounded = read(page)
    for field in ("tasks", "states"):
        assert bounded[field + "_truncated"]
        assert bounded[field] == full[field][:2]
    assert bounded["metrics"] == full["metrics"]
    rows = [
        {
            "pipeline": key,
            "actual": key,
            "ideal": report["metrics"],
            "physical": report["metrics"],
            "path": "directory with spaces/" + key,
            "efficiency": None,
            "reason": hazard,
        }
        for key in ("serial", "intra", "inter", "both")
    ]
    timeline.compare(rows, page)
    actual = read(page)
    assert len(actual) == 4
    assert actual[3]["path"] == "./directory%20with%20spaces/both"
    assert actual[3]["reason"] == hazard and actual[3]["efficiency"] is None
