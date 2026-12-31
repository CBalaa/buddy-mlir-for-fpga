#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Inspect E6 issue order in a verified BDL plan, with bounded K expansion."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from html import escape
from pathlib import Path

from bdl_stream import Program, advance_panel


@dataclass(frozen=True)
class Issue:
    seq: int  # Tile-local issue number, excluding repeat markers and skipped B loads.
    pc: int  # Static index into plan["program"].
    phase: str
    panel: str
    op: str
    args: str


def buffer_name(buf, *, vector_c=False):
    role = buf["role"]
    if vector_c and role in ("C", "D"):
        return role + str(buf["slot"])
    return (
        role + str(buf["slot"]) if role in ("A", "B") or buf["slot"] else role
    )


def spm_operand(plan, addr):
    vector_c = plan.get("panel_pipeline") == "vector-c"
    for buf in plan["resources"]["spm"]:
        if buf["addr"] <= addr < buf["addr"] + buf["bytes"]:
            return f"{buffer_name(buf, vector_c=vector_c)} @0x{addr:08x}"
    raise ValueError(f"no SPM allocation at {addr:#x}")


def operands(plan, ins, m, n, panel):
    op, role, reg, event = ins["op"], ins["role"], ins["reg"], ins["id"]
    if op.startswith("event.") or op in ("rvm.arrive", "rvv.arrive"):
        label = f"E{event}"
        if op == "event.wait":
            count = ins["count"]
            label += f" count={count}"
            if event == 0 and plan.get("input_events") == "merged":
                label += " (A/B + C)"
            if event == 0 and panel > 0 and plan["mode"] == "merge-ab-drain":
                label += " (merged drain)"
        if plan.get("event_consumer") == "rvv" and op.startswith("event."):
            label += " RVV"
            if op == "event.ack":
                label += " (v.inquire + srli)"
        return label
    if op in ("rvm.mul", "rvm.mma"):
        assign = "=" if op == "rvm.mul" else "+="
        return f"Acc{reg} {assign} M{ins['lhs']} * M{ins['rhs']}"
    if op in ("rvm.config", "rvv.fence"):
        return ""
    spm = spm_operand(plan, ins["addr"])
    if op.startswith("dma."):
        k = ins["panel"]
        coords = {"A": (m, k), "B": (n, k), "C": (m, n), "D": (m, n)}
        i, j = coords[role]
        ddr = f"{role}[{i},{j}]"
        if plan.get("direct_cd") and role in ("C", "D"):
            ddr += f" row={m * plan['tm']} col={n * plan['tn']} pitch={4 * plan['n']}"
        direction = (
            f"{spm} -> {ddr}" if op == "dma.store" else f"{ddr} -> {spm}"
        )
        return f"desc{ins['desc']} {direction} E{event}"
    if op == "rvv.relu":
        return f"{spm} count={ins['count']}"
    if op == "rvv.add":
        if plan.get("panel_pipeline") == "vector-c":
            lhs = spm_operand(plan, ins["lhs"])
            rhs = spm_operand(plan, ins["rhs"])
            return f"{spm} = {lhs} + {rhs} count={ins['count']}"
        return (
            f"{spm} = i32[0x{ins['lhs']:08x}] + "
            f"i32[0x{ins['rhs']:08x}] count={ins['count']}"
        )
    if op in ("rvm.load", "rvm.store"):
        register = ("M" if role in ("A", "B") else "Acc") + str(reg)
        direction = (
            f"{register} -> {spm}"
            if op == "rvm.store"
            else f"{spm} -> {register}"
        )
        return f"{direction} stride={ins['stride']}"
    raise ValueError(f"unsupported operation {op}")


def window(plan, m, n, panel, count):
    """Return selected panel steps and both ends of the output tile.

    A step starts at its A/B wait. In a pipeline it can submit a DMA for the
    *next* panel. DMA coordinates always refer to the actual packed panels.
    Skip whole pairs arithmetically, even for a window near the end of K.
    """
    res, phases, program = plan["resources"], plan["phases"], plan["program"]
    panels = res["k_panels"]
    if not (
        0 <= m < max(1, res["m_tiles"]) and 0 <= n < max(1, res["n_tiles"])
    ):
        raise ValueError("output tile outside the launch")
    if not (0 <= panel < max(1, panels) and 1 <= count <= 32):
        raise ValueError("panel outside the reduction or count outside 1..32")
    end = min(panels, panel + count)
    if plan.get("panel_pipeline") in ("overlap", "vector-c"):
        yield from panel_window(plan, m, n, panel, end)
        return
    begin, tail = phases["steady"]
    pairs = phases["repetitions"]
    if not (0 <= begin <= tail <= len(program)) or pairs < 0:
        raise ValueError("invalid steady phase")
    if pairs:
        if (
            tail - begin < 3
            or program[begin]["op"] != "repeat.begin"
            or program[begin]["count"] != pairs
            or program[tail - 1]["op"] != "repeat.end"
        ):
            raise ValueError("steady phase disagrees with repeat markers")
    elif begin != tail:
        raise ValueError("unexpected steady phase without repetitions")

    stream = Program(plan)
    if not stream.total:
        return
    tile = stream.ordinal(m, n)
    seq = 0
    current = -1
    writeback = False
    for part in stream.sections:
        rows = list(stream.resolve(tile, part))
        repeat = part.repeat or 1
        start, stop = 0, repeat
        if part.repeat is not None:
            # The first step can be peeled for the prior tile's writeback.
            # Skip pairs outside the window using the actual leading wait count.
            if (
                part.begin != begin + 1
                or part.end != tail - 1
                or part.repeat != pairs
            ):
                raise ValueError("invalid steady-state section")
            if (
                sum(
                    ins["op"] == "event.wait" and ins["id"] == 0
                    for *_, ins in rows
                )
                != 2
            ):
                raise ValueError("expected two input waits per K pair")
            start = min(repeat, max(0, (panel - current - 1) // 2))
            stop = min(repeat, max(0, (end - current) // 2))
            current += 2 * start
        for pair in range(start, stop):
            for index, (pc, target_m, target_n, ins) in enumerate(rows):
                op = ins["op"]
                if op == "event.wait" and ins["id"] == 0:
                    current += 1
                if op == "rvm.store" and part.delta != -1:
                    writeback = True
                if part.delta in (-2, -1, 1):
                    label = {-2: "prev2", -1: "prev", 1: "next"}[part.delta]
                elif part.delta == 2 and (target_m, target_n) != (m, n):
                    label = "prev"
                elif writeback:
                    label = "out"
                elif current == -1:
                    label = "seed"
                elif panel <= current < end:
                    label = f"K{current}"
                else:
                    continue
                if stream.independent:
                    # The plan's steady range describes repeated K pairs.
                    # Here the steady work is across output tiles instead.
                    phase = {0: "prologue", 2: "epilogue"}.get(
                        part.delta, "tile"
                    )
                elif part.repeat is not None:
                    phase = f"steady[{pair}]"
                else:
                    phase = "prologue" if pc < begin else "epilogue"
                yield Issue(
                    seq + pair * len(rows) + index,
                    pc,
                    phase,
                    label,
                    op,
                    operands(
                        plan,
                        advance_panel(ins, pair * 2),
                        target_m,
                        target_n,
                        current,
                    ),
                )
        seq += repeat * len(rows)
        if part.repeat is not None:
            current += 2 * (repeat - stop)


def panel_window(plan, m, n, begin, end):
    """Inspect a vector-add pipeline, preserving relative tile owners."""
    stream = Program(plan)
    tile = stream.ordinal(m, n)
    kstep = {}
    seq = 0
    for part in stream.sections:
        for pc, target_m, target_n, ins in stream.resolve(tile, part):
            op = ins["op"]
            phase = {0: "prologue", 2: "epilogue"}.get(part.delta, "steady")
            label = {-2: "prev2", -1: "prev", 1: "next"}.get(part.delta, "tile")
            panel = None
            if op == "rvm.load" and ins["role"] in "AB":
                # A and B rotate by output tile and stripe in vector-c.
                # Both physical slots represent the same logical K panel.
                panel = 0 if stream.vector_c else stream.panel_at(ins)
                kstep[ins["reg"]] = panel
            elif op in ("rvm.mul", "rvm.mma"):
                panel = kstep.get(ins["lhs"])
            if panel is None or begin <= panel < end:
                if panel is not None:
                    label += f"/K{panel}"
                yield Issue(
                    seq,
                    pc,
                    phase,
                    label,
                    op,
                    operands(plan, ins, target_m, target_n, panel or 0),
                )
            seq += 1


def groups(rows):
    """Fold consecutive matrix microsteps or a complete event handshake."""
    i = 0
    while i < len(rows):
        row = rows[i]
        j = i + 1
        if row.op == "event.wait":
            if [r.op for r in rows[j : j + 3]] == [
                "event.clear",
                "event.ack",
                "event.unbind",
            ]:
                j += 3
        elif row.op in ("rvm.load", "rvm.mul", "rvm.mma", "rvm.store"):
            allowed = (
                ("rvm.load", "rvm.mul", "rvm.mma")
                if row.op != "rvm.store"
                else ("rvm.store",)
            )
            while (
                j < len(rows)
                and rows[j].op in allowed
                and rows[j].seq == rows[j - 1].seq + 1
                and rows[j].panel == row.panel
            ):
                j += 1
        yield rows[i:j]
        i = j


def line(group):
    first, last = group[0], group[-1]
    seq, pc = str(first.seq), str(first.pc)
    text = f"{first.op} {first.args}".rstrip()
    if len(group) > 1:
        seq += f"-{last.seq}"
        pc += f"-{last.pc}"
        if first.op == "event.wait":
            ack = "v.inquire + srli" if "RVV" in first.args else "ack"
            text += f" -> clear -> {ack} -> unbind"
        else:
            counts = Counter(r.op for r in group)
            text = " + ".join(f"{op} x{count}" for op, count in counts.items())
    return f"{seq:17} {pc:8} {first.phase:14} {first.panel:9} {text}"


HEADER = f"{'Issue':17} {'PC':8} {'Phase':14} {'Step':9} BDL operation"


def summary(p, m, n):
    r, s, t = p["resources"], p["stats"], p["target"]
    vector_c = p.get("panel_pipeline") == "vector-c"
    yield f"BDLv1-mini   {p['m']}x{p['n']}x{p['k']}   {p['mode']}   B={'NK' if p['nk'] else 'KN'}   ReLU={p['relu']}"
    repeats = (
        "output iterations"
        if vector_c or p.get("panel_pipeline") == "overlap"
        else "steady pairs"
    )
    yield f"Grid {r['m_tiles']}x{r['n_tiles']}   tile {p['tm']}x{p['tn']}x{p['tk']}   K panels={r['k_panels']}   {repeats}={p['phases']['repetitions']}"
    conflicts = (
        "A/C banks 0,1,2 and B banks 0,2,1, see V2 bank_conflict"
        if p["banks"] == "colored"
        else "shared bank 0 (C and A2/B2), see V2 bank_conflict"
        if p.get("input_stages") == 3
        else f"{s['bank_conflict_pairs']} potential bank conflicts"
    )
    yield f"Kernel totals   {s['mma']} MMA   {s['dma_bytes']} B DMA   {s['sync']} sync   {conflicts}"
    yield f"Registers   M {r['m_registers']}/{t['m_registers']}   Acc {r['acc_registers']}/{t['acc_registers']}   SPM {s['spm_bytes']} B   {p['banks']}"
    if p.get("event_consumer") == "rvv":
        if vector_c:
            yield "vector-c   RVV consumes E0 A/B ready, E5 C ready, E3 product ready, E7 D ready, E2 writeback complete"
            yield "A, C and D rotate by output tile, B by N stripe. P stays in one slot."
        elif p.get("panel_pipeline") == "overlap":
            if p.get("join_c_product"):
                yield f"RVV consumes E0-E4/E7   E4 releases low K{p['k'] // 2}   E3 joins C DMA and RVM high K{p['k'] // 2}/product completion"
            else:
                yield f"RVV consumes E0-E5/E7   E4 releases low K{p['k'] // 2}   E3 releases high K{p['k'] // 2} and product stores"
            yield f"Two K{p['k'] // 2} sync groups, {r['k_panels']} K{p['tk']} DMA subtiles, resident B across M"
        else:
            events = (
                "E0/E2/E3" if p.get("input_events") == "merged" else "E0-E3"
            )
            yield f"RVV consumes {events}   v.inquire + srli before unbind   E2 producer drains RVM"
    if p.get("pin_first_a"):
        yield "A3 holds the first M tile across all N stripes"
    if p.get("direct_cd"):
        yield "C and D use full row-major DDR descriptors"
    if p.get("last_use"):
        yield "Reload M registers after the last reader of each K slice"
    if handoff := p.get("acc_handoff"):
        yield f"Acc handoff {handoff}   steady E2 arrive-to-wait {p['drain_at'] - handoff} MMA"
    if p.get("drain_at"):
        yield (
            f"Inputs {p['input_stages']} stages ({p['input_events']} events)   "
            f"Acc groups {p['acc_groups']}   interleave C/D {p['interleave_cd']}"
        )
        yield (
            f"After MMA   E3(t-2) wait {p['writeback_wait_at']}   "
            f"E2(t-1) wait {p['drain_at']}   prefetch(t+1) {p['prefetch_at']}   "
            f"writeback(t-1) {p['writeback_at']}"
        )
    yield f"SPM base   default {t['default_base']:#010x}   engine {t['engine_base']:#010x}   bank size {t['bank_bytes']} B"
    for buf in r["spm"]:
        name = buffer_name(buf, vector_c=vector_c)
        yield f"Bank {buf['bank']}   {name:2}   0x{buf['addr']:08x}   {buf['bytes']:>6} B"
    if not p["program"]:
        yield "Empty output. No device operations."
        return
    stream = Program(p)
    if stream.cross:
        yield f"Pipeline {p['pipeline']}   traversal {p['order']}   prev/next work is addressed relative to the selected tile"
    role = stream.stationary
    inner = m if stream.nm else n
    strategy = (
        f"reload {role}"
        if not p["resident"]
        else (
            f"reuse resident {role}" if inner else f"populate resident {role}"
        )
    )
    if not r["k_panels"]:
        strategy = "no input panels"
    yield f"Output tile M={m} N={n}   {strategy}   tile-local issue order, no timing data"


def trace(rows, expand, html=False):
    previous = -1
    for group in groups(rows):
        skipped = group[0].seq - previous - 1
        if skipped:
            gap = f"... {skipped} issues outside panel window ..."
            yield f"<div>{gap}</div>" if html else gap
        previous = group[-1].seq
        if html:
            engine = escape(group[0].op.split(".")[0])
            title = escape(line(group))
            if len(group) == 1:
                yield f'<div class="{engine}">{title}</div>'
            else:
                detail = "\n".join(escape(line([row])) for row in group)
                opened = " open" if expand else ""
                yield f'<details class="{engine}"{opened}><summary>{title}</summary>{detail}</details>'
        elif expand:
            yield from (line([row]) for row in group)
        else:
            yield line(group)


# Native details and checkboxes keep a saved trace interactive offline.
STYLE = """
body{max-width:1060px;margin:3em auto;padding:0 1em;font:15px system-ui;color:#193453;background:#f6f8fa}
h1{letter-spacing:-.03em} pre,section{background:white;overflow:auto;padding:1.1em;border:1px solid #dae2e9;border-radius:10px}
pre,section{font:14px/1.6 monospace} section>*,section{white-space:pre}
section>*{padding-left:1.8em;border-left:4px solid currentColor;margin:2px 0}
summary{cursor:pointer;list-style-position:outside} summary:hover{background:#e9effa}
label{margin-right:1em;cursor:pointer;font-weight:600} input{accent-color:#163655}
.dma{color:#005d98;background:#ecf5ff}.event{color:#905112;background:#fff8e5}
.rvm{color:#134f4c;background:#ebf7f4}.rvv{color:#7a3689;background:#faf1ff}
#dma:not(:checked)~section .dma,#event:not(:checked)~section .event,
#rvm:not(:checked)~section .rvm,#rvv:not(:checked)~section .rvv{display:none}
"""


def report(lines, rows, expand):
    controls = "".join(
        f'<input type="checkbox" id="{name}" checked><label for="{name}" class="{name}">{name.upper()}</label>'
        for name in ("dma", "event", "rvm", "rvv")
    )
    issues = "".join(trace(rows, expand, html=True))
    facts = escape("\n".join(lines))
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>BDLv1-mini · E6 issue order</title><style>{STYLE}</style>
<h1>BDLv1-mini · E6 issue order</h1>
<pre>{facts}</pre>
<p>Toggle engines or open a group for its operands. PC indexes the static program.
An issue is a BDL operation. The step starts at the input wait and can prefetch the next panel.</p>
{controls}
<section>   {HEADER}{issues}</section>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "plan", type=Path, help="plan.json from bdl.py or --bdl-print-plan"
    )
    parser.add_argument(
        "--m-tile", type=int, default=0, help="zero-based output row tile"
    )
    parser.add_argument(
        "--n-tile", type=int, default=0, help="zero-based output column tile"
    )
    parser.add_argument(
        "--panel", type=int, default=0, help="first K panel step to show"
    )
    parser.add_argument(
        "--count", type=int, default=4, help="number of panels to show (1..32)"
    )
    parser.add_argument(
        "--expand", action="store_true", help="show individual instructions"
    )
    parser.add_argument(
        "--html", type=Path, help="also save a standalone interactive report"
    )
    args = parser.parse_args()
    try:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        rows = list(
            window(plan, args.m_tile, args.n_tile, args.panel, args.count)
        )
        lines = list(summary(plan, args.m_tile, args.n_tile))
        if args.html:
            if args.html.resolve() == args.plan.resolve():
                parser.error("HTML output would overwrite the input plan")
            args.html.write_text(
                report(lines, rows, args.expand), encoding="utf-8"
            )
        print(*lines, sep="\n")
        if rows:
            print(HEADER)
            print(*trace(rows, args.expand), sep="\n")
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        parser.error(f"cannot inspect plan: {error}")


if __name__ == "__main__":
    main()
