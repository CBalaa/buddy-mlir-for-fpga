#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Replay Patch15 cross-issue, compressed and vector probes entirely offline.

The executable input is the measured interval in each archived objdump. UART
counters are read separately and used only to qualify observations and score
the model. No archived Python or device code is executed.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from physical_machine import configuration, simulate_stream

# Excludes calibration, pilot and incomplete archives. Values are trial counts.
GROUPS = {
    "head": 240,
    "controls": 228,
    "depth2": 288,
    "window": 258,
    "split": 288,
    "vgate": 252,
    "reverse": 192,
    "natural": 216,
}
VECTOR_GROUPS = {"vector": 288, "third": 192}
GATED = {"vgate", *VECTOR_GROUPS}

# Original probes use .option norvc. The extension also tests c.addi a6,1.
# Reject unrecognized instructions instead of counting them as nops.
WORDS = {
    0x0025B00B: {"op": "m.wfe", "event": 0, "count": 1},
    0x0030300B: {"op": "m.clear", "event": 0},
    0x81102073: {"op": "m.csr", "event": 0},
    0x0050300B: {"op": "m.arrive", "event": 1},
    0xA8D6002B: {
        "op": "m.load",
        "reg": 0,
        "role": "A",
        "rows": 16,
        "stride": 32,
        "bytes": 512,
        "addr": 0xA00000,
    },
    0x9410042B: {"op": "m.mma", "work": 8192, "reg": 8, "lhs": 0, "rhs": 1},
    0x0805A00B: {"op": "v.wfe", "event": 0, "count": 1},
    0x0895A00B: {"op": "v.wfe", "event": 9, "count": 1},
    0x0C00200B: {"op": "v.clear", "event": 0},
    0x0410200B: {"op": "v.arrive", "event": 1},
    0x00002F8B: {"op": "v.inquire", "event": 0, "dst": "t6"},
    0x00102F8B: {"op": "v.inquire", "event": 1, "dst": "t6"},
    0x005FDF93: {"op": "scalar", "src": ["t6"], "dst": "t6"},
    0x000F900B: {"op": "event.unbind", "event": 0, "src": ["t6"]},
    0x0208E407: {
        "op": "v.load",
        "addr": 0xA00800,
        "bytes": 32,
        "reg": 8,
        "work": 8,
    },
    0x1E804457: {"op": "v.max", "reg": 8, "lhs": 8, "work": 8},
    0x1E904557: {"op": "v.max", "reg": 10, "lhs": 9, "work": 8},
    0x0208E507: {
        "op": "v.load",
        "addr": 0xA00800,
        "bytes": 32,
        "reg": 10,
        "work": 8,
    },
    0x0202E427: {
        "op": "v.store",
        "addr": 0xA20000,
        "bytes": 32,
        "reg": 8,
        "work": 8,
    },
    0x0290B4D7: {"op": "v.add", "reg": 9, "lhs": 9, "work": 8},
    0x0067000B: {"op": "dma.prepare", "csr": 6},
    0x0037800B: {"op": "dma.prepare", "csr": 3},
    0x008E800B: {"op": "dma.prepare", "csr": 8},
    0x009E800B: {"op": "dma.prepare", "csr": 9},
    0x1810000B: {"op": "dma.event", "event": 1},
    0x1880000B: {"op": "dma.event", "event": 8},
    0x00000013: {"op": "scalar"},
    0x00168F93: {"op": "scalar", "src": ["a3"], "dst": "t6"},
    0x00180813: {"op": "scalar", "src": ["a6"], "dst": "a6"},
    0x0805: {"op": "scalar", "src": ["a6"], "dst": "a6"},
    0x007E0E33: {"op": "scalar", "src": ["t3", "t2"], "dst": "t3"},
    0xFFF38393: {"op": "scalar", "src": ["t2"], "dst": "t2"},
    0xFE039CE3: {"op": "branch", "src": ["t2"]},
}


def bodies(dump, binary):
    """Get instruction words between the probe's begin and marker symbols."""
    entry = re.search(r"^([0-9a-f]+) <_start>:", dump, re.M)
    if not entry:
        raise ValueError("missing probe entry address")
    base = int(entry[1], 16)
    symbols = (
        r"^([0-9a-f]+) <(issue_\w+)_begin>:\n(.*?)^([0-9a-f]+) <\2_marker>:"
    )
    result = {}
    for start, name, body, stop in re.findall(symbols, dump, re.M | re.S):
        begin, end = int(start, 16) - base, int(stop, 16) - base
        words, cursor = [], begin
        for pc, word in re.findall(
            r"^\s*([0-9a-f]+):\s+([0-9a-f]{4}|[0-9a-f]{8})\s", body, re.M
        ):
            value, size = int(word, 16), len(word) // 2
            if (
                int(pc, 16) != base + cursor
                or (value & 3 == 3) != (size == 4)
                or value.to_bytes(size, "little")
                != binary[cursor : cursor + size]
            ):
                raise ValueError(f"dump/BIN mismatch in {name} at 0x{pc}")
            cursor += size
            words.append(value)
        if not words or begin < 0 or cursor != end or name in result:
            raise ValueError(f"missing or duplicate instructions in {name}")
        result[name] = words
    return result


def instructions(words, case, natural):
    """Expand the sole fixed-trip loop. LAUNCH direction is set before begin."""
    stream = []
    if natural:
        # probe.c launches a real producer before calling the timed function.
        # Delay selects its byte count. It is not a timestamp for E0.
        size = {450: 32768, 1300: 65536}[case["delay"]]
        stream.append(
            {"op": "dma.load", "event": 0, "addr": 0xA30000, "bytes": size}
        )
    for index, word in enumerate(words):
        if word == 0x0CB8000B:
            if not stream or stream[-1]["op"] != "dma.event":
                raise ValueError("LAUNCH without adjacent E_ARRIVE")
            store = case["target"] in ("store", "storealu")
            inst = {
                "op": "dma.store" if store else "dma.load",
                "event": stream[-1]["event"],
                "bytes": 1024,
                "addr": 0xA10000,
                "src": ["a6"],
            }
        elif word in WORDS:
            inst = WORDS[word].copy()
            if natural and inst["op"] == "m.load":
                inst["addr"] = 0xA30000 + size - 512
        else:
            raise ValueError(f"unknown probe instruction 0x{word:08x}")
        inst.update(word=word, compressed=word & 3 != 3)
        stream.append(inst)
        if inst["op"] == "branch":
            # add, decrement, bnez. t2 = 640 before the timed interval.
            if words[index - 2 : index] != [0x007E0E33, 0xFFF38393]:
                raise ValueError("unexpected branch in probe")
            body = stream[-3:]
            inst["taken"] = True
            stream.extend(i.copy() for _ in range(639) for i in body)
            stream[-1]["taken"] = False
    return stream


def read_trials(uart, cases, count):
    """Read raw P lines. Older images lack the two extra E8 columns."""
    lines = uart.splitlines()
    verdict = (
        f"X PASS trials={count} matched={count * 256} dma=pass "
        "rvv=pass scalar=pass guards=pass snapshots=pass"
    )
    if (
        "BDL BOOT" not in lines
        or lines.count(verdict) != 1
        or re.search(r"\b(FAIL|TRAP|mismatch)\b|middle omitted", uart)
    ):
        raise ValueError("missing or invalid UART self-check")
    rows = []
    for line in lines:
        if not line.startswith("P "):
            continue
        v = list(map(int, line.split()[1:]))
        if (
            len(v) not in (54, 56)
            or v[0] != len(rows)
            or not 0 <= v[1] < len(cases)
        ):
            raise ValueError(f"invalid UART trial {len(rows)}")
        # After the first 30 counters and optional E8, two consecutive
        # Matrix snapshots have 12 counters each. Never use the cleanup
        # snapshot for predicting pre-trigger acceptance or completion.
        if v[-3] != v[-7] or v[-10] != 0:
            raise ValueError(f"unfinished matrix work at trial {v[0]}")
        rows.append(
            {
                "i": v[0],
                "idx": v[1],
                "e0": v[16],
                "wm": v[17],
                "e1": v[19],
                "e8": v[30] if len(v) == 56 else None,
                "marker": int(v[23] == v[0] + 1),
                "vdec": v[27],
                "order": v[-23],
                "fifo": v[-22],
                "accept": v[-19],
                "dispatch": v[-18],
                "mem": v[-17],
                "cpu": v[-15],
            }
        )
    if len(rows) != count or Counter(r["idx"] for r in rows) != Counter(
        dict.fromkeys(range(len(cases)), 3)
    ):
        raise ValueError("incomplete UART trial set")
    return rows


def predict(words, case, tag, config=None):
    """Score order relative to release, never subtract Host and Device clocks."""
    natural = tag == "natural"
    stream = instructions(words, case, natural)
    # Long independent releases delimit an unresolved wait. The probe's
    # early read and later snapshot must both precede the release. A ready
    # control instead has E0 available at entry.
    horizon = case["delay"]
    arrivals = {} if natural else {0: [0 if case["ready"] else horizon]}
    if tag in GATED:
        # The Host releases E9 independently after the observation and E0.
        # Place it just outside the scored interval, including ready controls.
        arrivals[9] = [horizon + 1]
    sim = simulate_stream(stream, config, arrivals=arrivals)
    records = sim["instructions"]
    if natural:
        horizon = records[0]["event_time"]

    def early(i, key):
        return i[key] is not None and i[key] < horizon

    matrix = [i for i in records if i["op"].startswith("m.")]
    accepted = sum(early(i, "accept") for i in matrix)
    dispatched = sum(early(i, "dispatch") for i in matrix)
    result = {
        "accept": accepted,
        "dispatch": dispatched,
        "fifo": accepted - dispatched,
        "cpu": sum(early(i, "completed") for i in matrix),
        "mem": sum(i["op"] == "m.load" and early(i, "start") for i in matrix),
    }
    for i in records:
        if i["op"] in ("dma.load", "dma.store", "v.arrive", "m.arrive") and i[
            "event"
        ] in (1, 8):
            result[f"e{i['event']}"] = int(early(i, "event_time"))
    if case["target"] == "scalar":
        # The uncached marker follows the whole loop. A missing marker
        # says nothing about how many of its individual ALU ops executed.
        result["marker"] = int(early(records[-1], "retire"))
    if tag in GATED or tag == "reverse":
        # The snapshot is taken in the stable gated interval. WFE has
        # already dispatched. VIB entries have not yet reached this queue.
        queued = sum(
            i["engine"] == "rvv"
            and early(i, "decode")
            and not early(i, "dispatch")
            for i in records
        )
        result["decoder_present"] = int(queued > 0)
        result["decoder_occupancy"] = queued
    return result


def archive_reader(directory):
    """Check each consumed file against the archive's own SHA256SUMS."""
    directory = Path(directory)
    manifest = {}
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ", 1)
        manifest[path] = digest

    def read(path):
        data = (directory / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest.get(path):
            raise ValueError(f"checksum mismatch for {path}")
        return data

    return read


def evaluate(directory, config=None, *, compressed=None, vector=None):
    """Audit UART, case table, measured binaries and per-condition predictions."""
    config = configuration(config)
    original = archive_reader(directory)
    sources = {tag: (count, original) for tag, count in GROUPS.items()}
    if compressed:
        sources["compressed"] = (180, archive_reader(compressed))
    if vector:
        extension = archive_reader(vector)
        for tag, count in VECTOR_GROUPS.items():
            sources[tag] = (count, extension)
    totals = Counter()
    fields = {}
    groups = {}
    details = []
    for tag, (trials, read) in sources.items():
        summary = json.loads(read(f"{tag}/board/summary.json"))
        uart = read(f"{tag}/board/uart.txt")
        binary = read(f"{tag}/kernel.bin")
        if (
            summary["hardware"]["release"] != "ra-hl28-patch15"
            or summary["serviceStatus"] != "completed"
            or summary["errors"]
            or not summary["capturedBinMatched"]
            or summary["verdict"] != "PASS"
            or not summary["configMatched"]
            or summary["uartSha256"] != hashlib.sha256(uart).hexdigest()
            or summary["binSha256"] != hashlib.sha256(binary).hexdigest()
            or read(f"{tag}/board/archived.bin") != binary
        ):
            raise ValueError(f"invalid Patch15 archive for {tag}")
        cases = json.loads(read(f"{tag}/cases.json"))
        rows = read_trials(uart.decode(), cases, trials)
        programs = bodies(read(f"{tag}/kernel.dump").decode(), binary)
        group = Counter(
            trials=trials,
            cases=len(cases),
            qualified=0,
            matched=0,
            mismatched=0,
            unqualified=0,
        )
        for idx, case in enumerate(cases):
            observations = [r for r in rows if r["idx"] == idx]
            predicted = predict(programs[case["name"]], case, tag, config)
            observed = []
            for row in observations:
                if tag == "natural" and not (
                    row["wm"] == 64 and row["order"] & 7 == 3 and row["e0"] == 0
                ):
                    group["unqualified"] += 1
                    observed.append(
                        {
                            "i": row["i"],
                            "unqualified": True,
                            "e0": row["e0"],
                            "wm": row["wm"],
                            "order": row["order"],
                        }
                    )
                    continue
                group["qualified"] += 1
                row["decoder_present"] = row["vdec"] & 1
                # DECODER_STATUS[10,2:1] counts decoded entries only.
                status = row["vdec"]
                row["decoder_occupancy"] = ((status >> 8) & 4) | (
                    (status >> 1) & 3
                )
                actual = {key: row[key] for key in predicted}
                for key, value in predicted.items():
                    score = fields.setdefault(
                        key, Counter(matched=0, mismatched=0)
                    )
                    score[
                        "matched" if value == actual[key] else "mismatched"
                    ] += 1
                    if key in ("e1", "e8", "marker", "decoder_present"):
                        score["seen" if actual[key] else "unseen"] += 1
                        if value != actual[key]:
                            score[
                                "missed" if actual[key] else "overpredicted"
                            ] += 1
                group["matched" if predicted == actual else "mismatched"] += 1
                if "decoder_present" in predicted:
                    actual["decoder_status"] = status
                observed.append({"i": row["i"], **actual})
            details.append(
                {
                    "tag": tag,
                    "idx": idx,
                    "case": case,
                    "predicted": predicted,
                    "observed": observed,
                }
            )
        groups[tag] = {
            "job": summary["seq"],
            "bin_sha256": summary["binSha256"],
            "uart_sha256": summary["uartSha256"],
            "warnings": summary.get("warnings", []),
            **group,
        }
        totals.update(group)
    return {
        "offline_estimate": True,
        "configuration": config,
        "totals": totals,
        "groups": groups,
        "fields": fields,
        "scope": [
            "Replay of early observations and ready controls. No cycle calibration.",
            "The original probes informed the model. Compressed probes are separate.",
            "CPU Completed, RVM dispatch, FIFO and load requests are separate counters.",
            "An absent event is not evidence that its command was never accepted.",
            "Same-channel DMA acceptance and start times were not directly observed.",
            "Decoder occupancy is scored in gated intervals, not as a stage timestamp.",
            "Raw DECODER_STATUS includes other bits outside the scoring criteria.",
            "Natural DMA trials outside the observed E0 wait are excluded from scoring.",
            "The original boundary tests use uncompressed straight-line sequences.",
            "Optional compressed probes cover c.addi a6,1 and mixed addi chains only.",
        ],
        "conditions": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Patch15 cross-issue archive root"
    )
    parser.add_argument(
        "--config", type=Path, help="physical machine JSON overrides"
    )
    parser.add_argument(
        "--compressed", type=Path, help="optional #49924 archive root"
    )
    parser.add_argument(
        "--vector", type=Path, help="optional #49938 and #49939 archive root"
    )
    parser.add_argument(
        "--strict", action="store_true", help="fail on any qualified mismatch"
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="full per-condition JSON report"
    )
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text()) if args.config else None
        report = evaluate(
            args.directory,
            config,
            compressed=args.compressed,
            vector=args.vector,
        )
        if args.output:
            if any(
                root and args.output.resolve().is_relative_to(root.resolve())
                for root in (args.directory, args.compressed, args.vector)
            ):
                raise ValueError("write reports outside the input archive")
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    except (KeyError, OSError, ValueError) as e:
        parser.error(str(e))
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "conditions"}, indent=2
        )
    )
    if args.strict and report["totals"]["mismatched"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
