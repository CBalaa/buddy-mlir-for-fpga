#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Compare offline Patch15 predictions to archived 256^3 GEMM UART samples.

Replay both complete success paths between their two mcycle reads. The first
post-warmup sample is the comparison point, retaining all other samples.
No script in the supplied archive is executed. No board or network is used.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import patch15_library
import physical_stream
from device_trace import REGISTERS, _parse, _signed

PRIMARY = ("control", "rvv", "deferred", "library")
EXTRA = ("early", "late", "edges", "edges_rvv")


def _samples(uart, library):
    pattern = (
        r"GEMM_SCALE PASS format=int8-int32 n=256 cycles=(0x[0-9a-f]+) matched=65536 guards=pass"
        if library
        else r"BDL PASS matched=65536 guards=pass cycles=(0x[0-9a-f]+)"
    )
    verdict = re.findall("^" + pattern + "$", uart, re.M)
    if len(verdict) != 1 or "FAIL" in uart or not int(verdict[0], 16):
        raise ValueError("missing or conflicting UART verdict")
    cycles = int(verdict[0], 16)
    if library:
        return [cycles]
    if re.findall(r"^guard (\d+) ", uart, re.M) != list("01234567"):
        raise ValueError("incomplete Buddy guard checks")
    groups = re.findall(r"^warm=1 samples ([a-f0-9 ]+)$", uart, re.M)
    samples = (
        [int(s, 16) for s in groups[0].split()] if len(groups) == 1 else []
    )
    if len(samples) != 3 or not all(samples) or samples[0] != cycles:
        raise ValueError("invalid Buddy warm samples")
    return samples


def _buddy_timed(plan, dump_path):
    """Surround bdl_program with timed() and execute() from the measured BIN.

    The wrapper has one call per function. All conditional branches in
    execute() enter error paths after RET and are untaken on successful runs.
    """
    dump = dump_path.read_text()
    code = _parse(dump)
    labels = {
        label: int(pc, 16)
        for pc, label in re.findall(r"^([0-9a-f]+) <(\w+)>:", dump, re.M)
    }
    pc = labels["timed"]
    while pc in code and pc < labels["timed"] + 32:
        if code[pc][1] & ~0xF80 == 0xB0002073:
            break
        pc = code[pc][0]
    else:
        raise ValueError("missing Buddy mcycle interval")
    pc = code[pc][0]
    returns = []
    calls = 0
    errors = []
    for _ in range(100):
        end, word, op, args = code[pc]
        if word & ~0xF80 == 0xB0002073 and not returns:
            if calls != 1 or len(errors) != (
                5 if plan.get("event_consumer") == "rvv" else 4
            ):
                raise ValueError("unexpected Buddy status checks")
            return
        issue = physical_stream._decoded(
            code, pc, {"op": "fence"} if op == "fence" else None, tile=(0, 0)
        )
        if op == "jalr":
            prev = code[pc - 4]
            if prev[2] != "auipc" or prev[3][0] != "ra":
                raise ValueError("unexpected Buddy wrapper call")
            delta = _signed(prev[1] & ~4095, 32) + _signed(word >> 20, 12)
            target = (pc - 4 + delta) & ~1
            issue.update(
                op="branch", taken=True, target=target, src=["ra"], dst="ra"
            )
            yield issue
            if target == labels["execute"] and not returns:
                returns.append(end)
                pc = target
            elif target == labels["bdl_program"] and returns:
                calls += 1
                yield from physical_stream.expand(
                    plan, dump_path, spm_base=0xA00000
                )
                pc = end
            else:
                raise ValueError("unknown Buddy call target")
            continue
        if op == "ret" and returns:
            if any(target < end for target in errors):
                raise ValueError("unexpected branch into Buddy success path")
            end = returns.pop()
            issue.update(op="branch", taken=True, target=end)
        elif op == "bnez":
            errors.append(int(args[-1], 16))
            issue.update(
                op="branch", taken=False, target=errors[-1], src=[args[0]]
            )
            issue.pop("dst", None)
        elif op == ".insn" and word & 0x7FFF == 0x0B:
            issue.update(
                op="dma.prepare",
                csr=word >> 20,
                src=[REGISTERS[word >> 15 & 31]],
            )
            issue.pop("dst", None)
        elif op == ".insn" and word & ~0xF80 == 0x0520000B:
            issue.update(dst=REGISTERS[word >> 7 & 31])
        elif op == "lw":
            issue.update(src=[args[1].split("(")[1].strip(")")])
        elif op == "csrwi":
            issue.pop("dst", None)
        elif op not in (
            "fence",
            "auipc",
            "addi",
            "li",
            "lui",
            "and",
            "andi",
            "ld",
            "sd",
            "csrr",
        ):
            raise ValueError(f"unsupported Buddy wrapper operation {op}")
        yield issue
        pc = end
    raise ValueError("incomplete Buddy timed call")


def load_case(root, name):
    """Return independently qualified board evidence and the timed issue list."""
    if name not in PRIMARY + EXTRA:
        raise ValueError("unknown Patch15 GEMM case")
    library = name == "library"
    folder = root / ("lib256" if library else name)
    board = folder if library else folder / "board"
    manifest = {
        key: digest
        for digest, key in (
            line.split(maxsplit=1)
            for line in (root / "SHA256SUMS").read_text().splitlines()
        )
    }

    def verify(path):
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != manifest.get(str(path.relative_to(root))):
            raise ValueError(f"SHA256 mismatch for {path}")
        return digest

    verify(board / "job.json")
    job = json.loads((board / "job.json").read_text())
    if (
        job["status"] != "completed"
        or job.get("error")
        or job["hardware"]["release"] != "ra-hl28-patch15"
    ):
        raise ValueError(f"unqualified board run for {name}")
    bin_hash = verify(board / "archived.bin")
    uart_hash = verify(board / "uart.txt")
    binary = (board / "archived.bin").read_bytes()
    uart = (board / "uart.txt").read_text()
    samples = _samples(uart, library)
    if library:
        archive = root / "dense8-25856.zip"
        verify(archive)
        with ZipFile(archive) as package:
            if package.read("int8-int32/256/candidate.bin") != binary:
                raise ValueError("library BIN differs from board archive")
        stream = list(patch15_library.expand(archive))
    else:
        if verify(folder / "kernel.bin") != bin_hash:
            raise ValueError("Buddy BIN differs from board archive")
        verify(folder / "kernel.dump")
        verify(folder / "plan.json")
        plan = json.loads((folder / "plan.json").read_text())
        stream = list(_buddy_timed(plan, folder / "kernel.dump"))
    for issue in stream:
        offset = issue["pc"] - 0x80000000
        width = 2 if issue["compressed"] else 4
        if (
            offset < 0
            or issue["word"].to_bytes(width, "little")
            != binary[offset : offset + width]
        ):
            raise ValueError(f"{name} BIN mismatch at 0x{issue['pc']:x}")
    evidence = {
        "job": job["seq"],
        "uart_verdict": next(
            line for line in uart.splitlines() if " PASS " in line
        ),
        "hardware": job["hardware"],
        "status": job["status"],
        "uart_pass": True,
        "uart_sha256": uart_hash,
        "bin_sha256": bin_hash,
        "warnings": [
            line for line in uart.splitlines() if line.startswith("[UART")
        ]
        + ([job["notice"]] if job.get("notice") else []),
        "samples": samples,
        "measured_cycles": samples[0],
    }
    return evidence, stream


def distance(stream):
    """Count instructions strictly between m.arrive and the same event's WFE."""
    spans = []
    pending = None
    event_ids = set()
    for index, issue in enumerate(stream):
        kind = issue["op"]
        if kind == "m.arrive":
            if pending is not None:
                raise ValueError("multiple outstanding matrix arrivals")
            pending = index
            event_ids.add(issue["event"])
        elif (
            kind in ("m.wfe", "v.wfe")
            and pending is not None
            and stream[pending]["event"] == issue["event"]
        ):
            between = Counter(x["op"] for x in stream[pending + 1 : index])
            spans.append(
                {
                    "instructions": index - pending - 1,
                    "mma": between["m.mma"],
                    "matrix_loads": between["m.load"],
                    "matrix_stores": between["m.store"],
                    "dma_launches": between["dma.load"] + between["dma.store"],
                }
            )
            pending = None
    if pending is not None or len(spans) != 64 or len(event_ids) != 1:
        raise ValueError("incomplete matrix drain sequence")
    return {
        "event": event_ids.pop(),
        "count": len(spans),
        "histograms": {key: Counter(s[key] for s in spans) for key in spans[0]},
        "last": spans[-1],
    }


def compare(root, config, *, all_cases=False, traces=None):
    from physical_machine import configuration, simulate_stream

    config = configuration(config)

    cases = {}
    for name in PRIMARY + (EXTRA if all_cases else ()):
        row, stream = load_case(root, name)
        if cases and row["hardware"] != cases["control"]["hardware"]:
            raise ValueError("inconsistent hardware across GEMM runs")
        row["distance"] = distance(stream)
        row["instruction_counts"] = Counter(x["op"] for x in stream)
        row["instructions"] = len(stream)
        row["dma_bytes"] = sum(
            x["bytes"] for x in stream if x["op"] in ("dma.load", "dma.store")
        )
        result = simulate_stream(stream, config, complete=True)
        if len(result["instructions"]) != len(stream):
            raise ValueError(f"incomplete offline replay for {name}")
        if traces:
            traces.mkdir(parents=True, exist_ok=True)
            (traces / f"{name}.json").write_text(json.dumps(result) + "\n")
        row["metrics"] = result["metrics"]
        row["predicted_cycles"] = result["metrics"]["cycles"]
        row["error_cycles"] = row["predicted_cycles"] - row["measured_cycles"]
        row["error_percent"] = (
            100 * row["error_cycles"] / row["measured_cycles"]
        )
        cases[name] = row
    for row in cases.values():
        for source in ("measured", "predicted"):
            key = f"{source}_cycles"
            row[f"{source}_speedup_over_control"] = (
                cases["control"][key] / row[key]
            )
            row[f"{source}_fraction_of_library_throughput"] = (
                cases["library"][key] / row[key]
            )
    return {
        "prediction": "offline model estimate",
        "scope": "Success path between mcycle reads, first warm UART sample. Error = predicted - measured.",
        "config": config,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="directory of archived board runs"
    )
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="JSON model overrides")
    parser.add_argument(
        "--traces", type=Path, help="directory for full offline timing traces"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="include four additional wait-placement variants",
    )
    args = parser.parse_args()
    try:
        for output in (args.output, args.traces):
            if output and output.resolve().is_relative_to(
                args.archive.resolve()
            ):
                raise ValueError(
                    "write comparison outputs outside the input archive"
                )
        config = json.loads(args.config.read_text()) if args.config else {}
        report = compare(
            args.archive, config, all_cases=args.all, traces=args.traces
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    except (KeyError, ValueError, OSError, BadZipFile) as exc:
        parser.error(str(exc))
    print("case       UART cycles  estimated cycles  signed error")
    for name, row in report["cases"].items():
        print(
            f"{name:10} {row['measured_cycles']:11} {row['predicted_cycles']:17} {row['error_percent']:+12.2f}%"
        )


if __name__ == "__main__":
    main()
