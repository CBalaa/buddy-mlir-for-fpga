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
                or (
                    op == "tile.begin"
                    and insn["delta"] not in (-2, -1, 0, 1, 2)
                )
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
        self.independent = bool(plan.get("drain_at"))
        self.input_stages = plan.get("input_stages", 2)
        self.acc_groups = plan.get("acc_groups", 1)
        self.acc_count = (tm // 16) * (tn // 16)
        self.input_events = plan.get("input_events", "split")
        if self.independent:
            self._check_independent()
        elif (
            self.input_stages != 2
            or self.acc_groups != 1
            or self.input_events != "split"
            or plan.get("interleave_cd")
            or plan.get("prefetch_at")
            or plan.get("writeback_at")
            or plan.get("writeback_wait_at")
            or any(part.delta == -2 for part in self.sections)
        ):
            raise ValueError(
                "independent template requires a drain issue point"
            )
        if self.cross:
            target = plan["target"]
            self.start = target["engine_base"] + target["bank_bytes"]
            self.step = (
                (tm + tn) * tk
                if plan["banks"] == "compact"
                else target["bank_bytes"]
            )
            if self.input_stages == 3:
                page = target["page_bytes"]
                end = target["engine_base"] + 3 * self.cd_bytes
                # A2/B2 follow the three C slots on a fresh page in bank 0.
                third = (end + page - 1) // page * page
                self.offsets = (0, self.step, third - self.start)
        elif any(part.delta is not None for part in self.sections):
            raise ValueError("tile guard requires a cross-tile pipeline")

    def _check_independent(self):
        plan = self.plan
        if (
            not self.cross
            or self.total < 2
            or self.panels != 1
            or not plan.get("defer_drain")
            or plan["depth"] != 2
            or plan.get("event_consumer") != "rvv"
            or plan["mode"] != "double-buffer"
            or plan["relu"]
        ):
            raise ValueError(
                "independent issue points require single-panel RVV cross-tile GEMM"
            )
        if self.input_stages not in (2, 3):
            raise ValueError("invalid input stages")
        if self.input_stages == 3 and plan["banks"] != "split":
            raise ValueError("three input stages require split banks")
        if (
            self.acc_groups not in (1, 2)
            or self.acc_groups * self.acc_count > 8
        ):
            raise ValueError("invalid Acc groups")
        if plan.get("interleave_cd") and self.acc_groups != 2:
            raise ValueError("interleaved C/D requires two Acc groups")
        if self.input_events not in ("split", "merged"):
            raise ValueError("invalid input events")
        points = (
            "drain_at",
            "prefetch_at",
            "writeback_at",
            "writeback_wait_at",
        )
        if not all(
            1 <= plan.get(k, 0) <= self.acc_count * (plan["tk"] // 32)
            for k in points
        ):
            raise ValueError("independent issue point outside MMA range")
        if self.input_stages == 2 and plan["prefetch_at"] < plan["drain_at"]:
            raise ValueError("DMA before E2 acknowledgement")
        if plan["writeback_at"] < max(
            plan["drain_at"], plan["writeback_wait_at"]
        ):
            raise ValueError("writeback before E2 or E3 acknowledgement")
        self.acc_slots = {
            (s["role"], s["slot"]): s["addr"]
            for s in plan["resources"]["spm"]
            if s["role"] in ("C", "D")
        }

    def coordinates(self, tile):
        if self.nm:
            n, m = divmod(tile, self.mt)
        else:
            m, n = divmod(tile, self.nt)
        return m, n

    def ordinal(self, m, n):
        return n * self.mt + m if self.nm else m * self.nt + n

    def acc_base(self, tile):
        return 8 + (tile % self.acc_groups) * self.acc_count

    def check_acc(self, owners, insn, tile):
        """Validate live Acc ownership in RVM order, independent of latency."""
        reg = insn["reg"]
        if insn["op"] == "rvm.mma":
            if owners.get(reg) != tile:
                raise ValueError("MMA uses wrong Acc generation")
            return
        role = insn["role"]
        if role not in ("C", "D"):
            return
        slot = tile % (self.input_stages if role == "C" else 2)
        row, col = divmod(reg - self.acc_base(tile), self.plan["tn"] // 16)
        offset = 64 * (row * self.plan["tn"] + col)
        if insn["addr"] - offset != self.acc_slots.get((role, slot)):
            raise ValueError("wrong Acc microtile address")
        if role == "C":
            if reg in owners:
                raise ValueError("Acc overwrite before previous store")
            owners[reg] = tile
        elif owners.pop(reg, None) != tile:
            raise ValueError("store uses wrong Acc generation")

    def dma_event(self, desc):
        return (0, 0, int(self.input_events == "split"), 3)[desc]

    def needs_drain(self, desc):
        # A third input stage lets t+1 prefetch while E2(t-1) is live.
        # Writeback always needs E2 because D(t-1) is its source.
        return self.plan.get("defer_drain") and (
            desc == 3 or self.input_stages == 2
        )

    def rotate(self, insn, tile, outer):
        """Rotate each operand by the generation of its target tile."""
        if self.independent and (
            insn["op"] == "rvm.mma"
            or (
                insn["op"] in ("rvm.load", "rvm.store")
                and insn["role"] in ("C", "D")
            )
        ):
            reg = insn["reg"]
            if not 8 <= reg < 8 + self.acc_count:
                raise ValueError("invalid static Acc register")
            insn = dict(insn, reg=reg - 8 + self.acc_base(tile))
        addr = insn.get("addr", 0)
        if not addr:
            return insn
        role = insn["role"]
        if role in ("A", "B"):
            # An odd panel count swaps the bank at each tile boundary.
            # Resident panels rotate at stripe boundaries.
            if role == self.stationary and self.plan["resident"]:
                tile = outer
            if self.input_stages == 3:
                return dict(insn, addr=addr + self.offsets[tile % 3])
            if tile % 2 and self.panels % 2:
                delta = (
                    self.step if addr < self.start + self.step else -self.step
                )
                return dict(insn, addr=addr + delta)
        elif role == "C":
            return dict(
                insn, addr=addr + (tile % self.input_stages) * self.cd_bytes
            )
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
        if delta in (-2, -1, 1):
            tile += delta
            if not 0 <= tile < self.total:
                return
        m, n = self.coordinates(tile)
        inner, outer = (m, n) if self.nm else (n, m)
        begin = part.begin
        if self.independent and delta == 2:
            # The tail observes E3(t-1) before issuing D(t). The second
            # E3 handshake therefore belongs to the current tile.
            handshake = (
                "event.wait",
                "event.clear",
                "event.ack",
                "event.unbind",
            )
            for pc, expected in enumerate(handshake, begin):
                if (
                    pc >= part.end
                    or self.program[pc]["op"] != expected
                    or self.program[pc]["id"] != 3
                ):
                    raise ValueError(
                        "missing final E3 acknowledgement of previous tile"
                    )
                yield pc, *self.coordinates(tile - 1), self.program[pc]
            begin += len(handshake)
        for pc in range(begin, part.end):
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

    def __iter__(self):
        owners = {}
        for tile in range(self.total):
            for step in self.iteration(tile):
                _, m, n, insn = step
                if self.independent and insn["op"] in (
                    "rvm.load",
                    "rvm.store",
                    "rvm.mma",
                ):
                    self.check_acc(owners, insn, self.ordinal(m, n))
                yield step
        if owners:
            raise ValueError("live Acc generation at program exit")


def dynamic_issues(plan):
    """Expand the full E6 submission stream in order, with no marker ops."""
    yield from Program(plan)
