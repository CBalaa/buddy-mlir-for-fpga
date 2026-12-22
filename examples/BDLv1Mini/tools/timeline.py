# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Export standalone, offline timing reports without a plotting dependency."""

import json
from html import escape
from pathlib import Path
from urllib.parse import quote

# The schedule JSON remains the source of truth. Keep the interactive view
# bounded for long reductions, without changing any full-program metrics.
_PREVIEW = 200_000


def _write(data, path, title):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    head, tail = template.split("{{DATA}}")
    with Path(path).open("w", encoding="utf-8") as page:
        page.write(head.replace("{{TITLE}}", escape(title)))
        # Prevent any embedded machine names or diagnostics from terminating
        # the JSON script element. All dynamic labels use DOM textContent.
        payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
        page.write(payload.replace("<", r"\u003c"))
        page.write(tail)


def render(report, path, title):
    """Render one schedule. Task IDs and dependency edges retain source IDs."""
    data = {
        key: report[key]
        for key in ("metrics", "machine", "spm")
        if key in report
    }
    for name in ("tasks", "states"):
        entries = report.get(name, [])
        data[name] = entries[:_PREVIEW]
        data[name + "_truncated"] = bool(
            report.get(name + "_truncated")
            or data["metrics"].get(name + "_truncated")
            or len(entries) > _PREVIEW
        )
    _write(data, path, title)


def compare(rows, path, title="流水策略对照"):
    """Render strategy metrics with relative links to each pair of timelines."""
    entries = []
    for row in rows:
        base = Path(row["path"] or ".")
        if base.is_absolute():
            raise ValueError("timeline links must be relative")
        entries.append({**row, "path": "./" + quote(base.as_posix())})
    _write(entries, path, title)
