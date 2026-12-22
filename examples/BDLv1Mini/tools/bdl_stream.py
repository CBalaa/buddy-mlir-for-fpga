# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Resolve a BDL tile program to dynamic operations, without unrolling K."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Section:
    """A straight-line sequence with a common guard and repeat count."""

    begin: int
    end: int
    delta: int | None = None
    repeat: int | None = None


def sections(program):
    """Split the static program at markers. Guarded work never repeats."""
    start = 0
    marker = None
    for pc, insn in enumerate(program):
        op = insn["op"]
        if op in ("tile.begin", "repeat.begin"):
            if (
                marker
                or (op == "repeat.begin" and insn["count"] <= 0)
                or (op == "tile.begin" and insn["delta"] not in (-1, 0, 1, 2))
            ):
                raise ValueError(f"invalid BDL {op}")
            if start < pc:
                yield Section(start, pc)
            start, marker = pc + 1, insn
        elif op in ("tile.end", "repeat.end"):
            if (
                not marker
                or marker["op"] != op.replace(".end", ".begin")
                or start >= pc
            ):
                raise ValueError(f"invalid BDL {op}")
            if op == "tile.end":
                yield Section(start, pc, delta=marker["delta"])
            else:
                yield Section(start, pc, repeat=marker["count"])
            start, marker = pc + 1, None
    if marker:
        raise ValueError(f"unterminated BDL {marker['op']}")
    if start < len(program):
        yield Section(start, len(program))


def advance_panel(insn, offset):
    if offset and insn["op"] == "dma.load" and insn["desc"] < 2:
        return dict(insn, panel=insn["panel"] + offset)
    return insn


class Program:
    """One output traversal, including conditional and interleaved work."""

    def __init__(self, plan):
        self.plan = plan
        self.program = plan["program"]
        self.sections = list(sections(self.program))
        self.cross = plan.get("pipeline") in ("inter", "both")
        order = plan.get("order", "nm")
        if order not in ("nm", "mn"):
            raise ValueError("invalid BDL tile traversal")
        self.nm = order == "nm"
        tm, tn, tk = plan["tm"], plan["tn"], plan["tk"]
        self.mt = (plan["m"] + tm - 1) // tm
        self.nt = (plan["n"] + tn - 1) // tn
        self.total = self.mt * self.nt
        self.panels = (plan["k"] + tk - 1) // tk
        self.stationary = "B" if self.nm else "A"
        self.cd_bytes = 4 * tm * tn
        if self.cross:
            target = plan["target"]
            self.start = target["engine_base"] + target["bank_bytes"]
            self.step = (
                (tm + tn) * tk
                if plan["banks"] == "compact"
                else target["bank_bytes"]
            )
        elif any(part.delta is not None for part in self.sections):
            raise ValueError("tile guard requires a cross-tile pipeline")

    def coordinates(self, tile):
        if self.nm:
            n, m = divmod(tile, self.mt)
        else:
            m, n = divmod(tile, self.nt)
        return m, n

    def ordinal(self, m, n):
        return n * self.mt + m if self.nm else m * self.nt + n

    def rotate(self, insn, tile, outer):
        """Map a static slot to its ping-pong partner for odd generations."""
        addr = insn.get("addr", 0)
        if not addr:
            return insn
        role = insn["role"]
        if role in ("A", "B"):
            # An odd panel count swaps the bank at each tile boundary.
            # Resident panels rotate at stripe boundaries.
            if role == self.stationary and self.plan["resident"]:
                tile = outer
            if tile % 2 and self.panels % 2:
                delta = (
                    self.step if addr < self.start + self.step else -self.step
                )
                return dict(insn, addr=addr + delta)
        elif tile % 2:
            return dict(insn, addr=addr + self.cd_bytes)
        return insn

    def resolve(self, tile, part):
        """Resolve one section of a loop iteration before adding its K offset."""
        delta = part.delta
        if (delta == 0 and tile != 0) or (
            delta == 2 and tile != self.total - 1
        ):
            return
        if delta in (-1, 1):
            tile += delta
            if not 0 <= tile < self.total:
                return
        m, n = self.coordinates(tile)
        inner, outer = (m, n) if self.nm else (n, m)
        for pc in range(part.begin, part.end):
            insn = self.program[pc]
            op = insn["op"]
            if op in ("dma.load", "dma.store"):
                if insn["first"] != (
                    self.plan.get("resident", False)
                    and insn["role"] == self.stationary
                ):
                    raise ValueError("conditional DMA requires resident input")
                if insn["first"] and inner:
                    continue
            elif op == "event.wait" and insn["first"] and inner:
                insn = dict(insn, count=insn["count"] - 1)
            if self.cross:
                insn = self.rotate(insn, tile, outer)
            yield pc, m, n, insn

    def iteration(self, tile):
        """Yield static PC, target tile M/N, and the resolved operation."""
        for part in self.sections:
            rows = self.resolve(tile, part)
            if part.repeat is None:
                yield from rows
            else:
                body = list(rows)
                for pair in range(part.repeat):
                    for pc, m, n, insn in body:
                        yield pc, m, n, advance_panel(insn, pair * 2)


def dynamic_issues(plan):
    """Expand the full E6 submission stream in order, with no marker ops."""
    stream = Program(plan)
    for tile in range(stream.total):
        yield from stream.iteration(tile)
