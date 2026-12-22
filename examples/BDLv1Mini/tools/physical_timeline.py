#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Export physical_machine.simulate_stream JSON to a Chrome/Perfetto trace.

One trace microsecond represents one offline estimated cycle. No board clock
conversion is applied. Use a .json.gz output to compress long issue streams.
"""

import argparse
import gzip
import json
from collections import deque
from itertools import groupby
from pathlib import Path

LABEL = "BDL V2 offline estimated cycles (1 trace us = 1 cycle, not wall time)"


def _open(path, mode):
    if path.suffix == ".gz":
        return gzip.open(path, mode + "t", encoding="utf-8", compresslevel=1)
    return path.open(mode, encoding="utf-8")


def _events(rows):
    """Stream slices in issue order, retaining only in-flight E6 credits."""
    tracks = {}

    def track(name):
        if name not in tracks:
            tracks[name] = len(tracks) + 1
            yield {
                "ph": "M",
                "name": "thread_name",
                "pid": 1,
                "tid": tracks[name],
                "args": {"name": name},
            }
        return tracks[name]

    def span(lane, category, name, start, end, args):
        tid = yield from track(lane)
        event = {
            "pid": 1,
            "tid": tid,
            "cat": category,
            "name": name,
            "ts": start,
            "args": args,
        }
        if end > start:
            yield dict(event, ph="X", dur=end - start)
        else:
            yield dict(event, ph="i", s="t")

    yield {
        "ph": "M",
        "name": "process_name",
        "pid": 1,
        "tid": 0,
        "args": {"name": LABEL},
    }
    retirements = deque()
    occupancy = 0

    def sample(at):
        nonlocal occupancy
        if occupancy != len(retirements):
            occupancy = len(retirements)
            yield {
                "ph": "C",
                "pid": 1,
                "tid": 0,
                "ts": at,
                "name": "E6 window",
                "args": {"outstanding": occupancy},
            }

    def release(until=None):
        while retirements and (until is None or retirements[0] <= until):
            at = retirements[0]
            while retirements and retirements[0] == at:
                retirements.popleft()
            # Retire before issue. Sample once after all changes at this cycle.
            if at != until:
                yield from sample(at)

    for issue, bundle in groupby(rows, key=lambda i: i["issue"]):
        yield from release(issue)
        for slot, row in enumerate(bundle):
            retirements.append(row["retire"])
            op = row["op"]
            stalls = row.get("stalls", {})
            if stalls:
                # Serialized dictionaries may have lost the order of reasons.
                yield from span(
                    "E6 stalls",
                    "stall",
                    " + ".join(stalls),
                    issue - sum(stalls.values()),
                    issue,
                    {"sequence": row["sequence"], **stalls},
                )
            yield from span(
                f"E6 issue {slot}", "issue", op, issue, issue + 1, row
            )
            if "unit" in row:
                # A pipelined MMA can accept new work before its result is ready.
                end = row.get("port_free", row["finish"])
                yield from span(row["unit"], "unit", op, row["start"], end, row)
            if op in ("m.wfe", "v.wfe"):
                # Only time actually waiting for arrivals, excluding prior
                # engine drain and the final WFE execution cycle.
                start = row["start"]
                end = max(start, row["event_time"])
                name = f"E{row['event']} gen {row['generation']}"
                yield from span(
                    row["engine"] + " Event waits",
                    "wait",
                    name,
                    start,
                    end,
                    row,
                )
        yield from sample(issue)
    yield from release()


def write_trace(report, path):
    """Write a simulate_stream result without materializing a second event list."""
    if (
        report.get("offline_estimate") is not True
        or report.get("model") != "bdl-v2"
    ):
        raise ValueError("expected a bdl-v2 offline simulate_stream report")
    info = {
        k: report[k]
        for k in ("model", "offline_estimate", "machine", "metrics")
    }
    info["timebase"] = LABEL
    rows = report["instructions"]
    with _open(Path(path), "w") as out:
        out.write('{"traceEvents":[')
        for index, event in enumerate(_events(rows)):
            if index:
                out.write(",\n")
            out.write(json.dumps(event, separators=(",", ":"), allow_nan=False))
        out.write('],"metadata":')
        json.dump(info, out, allow_nan=False)
        out.write("}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "report", type=Path, help="simulate_stream result (.json or .json.gz)"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="trace (.json or .json.gz)",
    )
    args = parser.parse_args()
    if args.report.resolve() == args.output.resolve():
        parser.error("use a separate trace output file")
    try:
        with _open(args.report, "r") as src:
            report = json.load(src)
        write_trace(report, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
