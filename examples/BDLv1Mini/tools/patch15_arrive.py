#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Replay Patch15 #49955 and optional successful store/reload probes offline.

Compare differences of median Device cycles within equal-length triples.
The timed UART interval includes a marker store absent from the model.
Neither these deltas nor a fence estimate establish a hardware ordering rule.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import mean, median

from patch15_probes import WORDS, archive_reader, bodies, read_trials
from physical_machine import configuration, simulate_stream

ARRIVE, NOP, FENCE = 0x0050300B, 0x13, 0x0FF0000F
LOAD, MMA = 0xA8D6002B, 0x9410042B
VARIANTS = {"end", "middle", "fenced"}


def setup(binary, symbols, name):
    """Read address and stride constants from the submitted RV64 image."""
    begin = symbols[name + "_begin"]
    marker = symbols[name + "_marker"]
    if not 0 <= symbols[name] < begin < marker or (begin - symbols[name]) % 4:
        raise ValueError(f"invalid timed interval in {name}")
    prefix = binary[symbols[name] : begin]
    if not prefix.endswith(bytes.fromhex("732f00b0")) or binary[
        marker : marker + 8
    ] != bytes.fromhex("2320a300732500b0"):
        raise ValueError(f"missing mcycle or marker in {name}")
    regs = {0: 0}
    # Only LUI, ADDI and ADDIW write a2..a7 in the probe prologues.
    for pos in range(0, len(prefix), 4):
        word = int.from_bytes(prefix[pos : pos + 4], "little")
        rd = (word >> 7) & 31
        if 12 <= rd <= 17:
            if word & 127 == 0x37:
                regs[rd] = word & 0xFFFFF000
            elif word & 0x707F in (0x13, 0x1B):
                imm = (word >> 20) - ((word >> 31) << 12)
                regs[rd] = regs[(word >> 15) & 31] + imm
            else:
                raise ValueError(f"unknown setup for {name}")
    return regs


def decode(name, words, regs, edge):
    """Match each measured word, including fence placement and Acc selection."""
    variant, shape = name.removeprefix("issue_none_").split("_", 1)
    pattern = (
        r"(\d{1,3})_(fresh|reuse)_(same|diff)"
        if edge
        else r"(\d{1,3})_(\d{1,3})"
    )
    spec = re.fullmatch(pattern, shape)
    if variant not in VARIANTS or not spec:
        raise ValueError(f"unsupported probe {name}")
    n = int(spec[1])
    ops = {
        ARRIVE: WORDS[ARRIVE],
        NOP: WORDS[NOP],
        FENCE: {"op": "fence"},
        MMA: WORDS[MMA],
    }
    if edge:
        load = 0xA32000 if spec[3] == "same" else 0xA00400
        if [regs[r] for r in range(12, 18)] != [
            0xA30000,
            0xA30400,
            0xA30800,
            0xA30C00,
            load,
            64,
        ]:
            raise ValueError(f"wrong bank or stride for {name}")
        first = 8 if spec[2] == "reuse" else 12
        before, after, compute = [], [], []
        for j in range(4):
            reg = first + j
            before.append(0xAD16042B + (j << 15) + (j << 7))
            after.append(0xA918002B + (reg << 7))
            compute.append(0x9410002B + (reg << 7))
            ops[before[-1]] = {
                "op": "m.store",
                "reg": 8 + j,
                "addr": regs[12 + j],
                "bytes": 1024,
            }
            ops[after[-1]] = {
                "op": "m.load",
                "reg": reg,
                "addr": load,
                "bytes": 1024,
            }
            ops[compute[-1]] = dict(WORDS[MMA], reg=reg)
        after += compute * n
    else:
        if (regs[12], regs[13]) != (0xA00000, 32):
            raise ValueError(f"wrong load setup for {name}")
        before = [LOAD] + [MMA] * n
        after = [LOAD + ((2 + j % 6) << 7) for j in range(int(spec[2]))]
        for r in range(8):
            ops[LOAD + (r << 7)] = dict(WORDS[LOAD], reg=r)
    mid = [
        NOP if variant == "end" else ARRIVE,
        FENCE if variant == "fenced" else NOP,
    ]
    tail = [ARRIVE if variant == "end" else NOP, FENCE]
    if words != before + mid + after + tail:
        raise ValueError(f"unexpected timed opcodes for {name}")
    return shape, variant, [ops[word] for word in words]


def replay(read, tag, config):
    def load(path):
        return read(f"{tag}/{path}")

    meta = json.loads(load("board/summary.json"))
    cases = json.loads(load("cases.json"))
    binary = load("kernel.bin")
    uart = load("board/uart.txt")
    dump = load("kernel.dump").decode()
    edge = tag != "arrive2"
    if (
        not cases
        or (not edge and (meta["seq"] != 49955 or len(cases) != 27))
        or meta["hardware"]["release"] != "ra-hl28-patch15"
        or meta["serviceStatus"] != "completed"
        or meta["verdict"] != "PASS"
        or not meta["configMatched"]
        or not meta["capturedBinMatched"]
        or meta["errors"]
        or meta["binSha256"] != hashlib.sha256(binary).hexdigest()
        or meta["uartSha256"] != hashlib.sha256(uart).hexdigest()
        or binary != load("board/archived.bin")
    ):
        raise ValueError(f"invalid Patch15 archive for {tag}")
    text = uart.decode()
    read_trials(text, cases, meta["rows"])
    # read_trials checks sequence, repetitions, self-check and queue drain.
    # Retain Device cycles (3) and final memory/MMA counts (-5, -4) too.
    rows = [
        list(map(int, line.split()[1:]))
        for line in text.splitlines()
        if line.startswith("P ")
    ]
    programs = bodies(dump, binary)
    if len(cases) != len(programs) or set(programs) != {
        c["name"] for c in cases
    }:
        raise ValueError(f"invalid case table for {tag}")
    symbols = {
        name: int(pc, 16)
        for pc, name in re.findall(r"^([0-9a-f]+) <(\w+)>:", dump, re.M)
    }
    offsets = {name: pc - symbols["_start"] for name, pc in symbols.items()}
    triples = {}
    for idx, case in enumerate(cases):
        name = case["name"]
        shape, variant, stream = decode(
            name, programs[name], setup(binary, offsets, name), edge
        )
        mem = sum(i["op"] in ("m.store", "m.load") for i in stream)
        mma = sum(i["op"] == "m.mma" for i in stream)
        samples = [r for r in rows if r[1] == idx]
        if any(r[-5:-3] != [mem, mma] or r[3] <= 0 for r in samples):
            raise ValueError(f"invalid final counters or cycles for {name}")
        triple = triples.setdefault(shape, {})
        if variant in triple or case["delay"] != 12000 or case["ready"] != 0:
            raise ValueError(f"unmatched controls in {name}")
        triple[variant] = dict(
            uart=median(r[3] for r in samples),
            samples=[r[3] for r in samples],
            **{
                key: simulate_stream(stream, params)["metrics"]["cycles"]
                for key, params in config.items()
            },
        )

    for triple in triples.values():
        if set(triple) != VARIANTS:
            raise ValueError("incomplete arrive triple")
        for a, b in (("middle", "end"), ("fenced", "middle")):
            triple[f"{a}_minus_{b}"] = {
                key: triple[a][key] - triple[b][key]
                for key in ("uart", *config)
            }
    errors = {}
    for key in ("middle_minus_end", "fenced_minus_middle"):
        errors[key] = {
            mode: mean(
                abs(t[key][mode] - t[key]["uart"]) for t in triples.values()
            )
            for mode in config
        }
    return {
        "job": meta["seq"],
        "trials": len(rows),
        "bin_sha256": meta["binSha256"],
        "uart_sha256": meta["uartSha256"],
        "dump_sha256": hashlib.sha256(dump.encode()).hexdigest(),
        "warnings": meta.get("warnings", []),
        "delta_mae_cycles": errors,
        "triples": triples,
    }


def evaluate(directory, edge=None):
    if edge is not None and not re.fullmatch(r"edge[0-9]*", edge):
        raise ValueError("expected edge archive name")
    read = archive_reader(directory)
    default = configuration()
    config = {
        "default": default,
        "toggled": dict(
            default, drain_on_arrive=not default["drain_on_arrive"]
        ),
    }
    tags = ["arrive2"] + ([edge] if edge else [])
    return {
        "offline_estimate": True,
        "configuration": config,
        "groups": {tag: replay(read, tag, config) for tag in tags},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--edge", help="optional successful suite, e.g. edge5")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    try:
        result = evaluate(args.directory, args.edge)
        report = json.dumps(result, indent=2)
        if args.output:
            if args.output.resolve().is_relative_to(args.directory.resolve()):
                raise ValueError("write reports outside the input archive")
            args.output.write_text(report + "\n")
        else:
            print(report)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
