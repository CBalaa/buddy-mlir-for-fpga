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
        self.overlap = plan.get("panel_pipeline", "off") == "overlap"
        self.vector_c = plan.get("panel_pipeline") == "vector-c"
        self.vector_add = self.overlap or self.vector_c
        self.carry_b = plan.get("reuse_b_registers", False)
        if self.carry_b and not self.overlap:
            raise ValueError("B register reuse requires panel overlap")
        self.join_c_product = plan.get("join_c_product", False)
        if self.join_c_product and not self.overlap:
            raise ValueError("join-c-product requires panel overlap")
        self.input_stages = plan.get("input_stages", 2)
        self.acc_groups = plan.get("acc_groups", 1)
        self.acc_count = (tm // 16) * (tn // 16)
        self.input_events = plan.get("input_events", "split")
        self.handoff = plan.get("acc_handoff", 0)
        self.pin_first_a = plan.get("pin_first_a", False)
        self.direct_cd = plan.get("direct_cd", False)
        if plan.get("banks") == "colored" and (
            not self.independent or self.input_stages != 3
        ):
            raise ValueError(
                "colored SPM requires three independent input stages"
            )
        if self.vector_add:
            if (
                self.independent
                or plan["pipeline"] != "both"
                or not self.nm
                or plan.get("event_consumer") != "rvv"
                or plan["mode"] != "double-buffer"
                or not plan["resident"]
                or (tm, tn) != (32, 64)
                or plan["m"] % tm
                or plan["n"] % tn
                or not plan["nk"]
                or not plan["init"]
                or plan["inplace"]
                or plan["relu"]
            ):
                raise ValueError("invalid panel overlap plan")
            if self.vector_c:
                if (
                    not 64 <= plan["k"] <= tk <= 256
                    or tk & (tk - 1)
                    or self.total <= 0
                    or self.input_stages != 2
                    or self.acc_groups != 1
                    or plan["banks"] != "split"
                    or plan["retire_at"] != 2 * self.acc_count
                ):
                    raise ValueError("invalid vector-c plan")
                self.panels_per_group = 1
            else:
                if (
                    (tk != 256 and not (tk in (64, 128) and self.panels == 4))
                    or plan["k"] % (2 * tk)
                    or self.panels not in (2, 4)
                    or (
                        (self.carry_b or self.join_c_product)
                        and self.panels != 4
                    )
                ):
                    raise ValueError("invalid panel overlap plan")
                self.panels_per_group = self.panels // 2
            self.slots = {
                (s["role"], s["slot"]): s["addr"]
                for s in plan["resources"]["spm"]
            }
        elif self.independent:
            self._check_independent()
        elif (
            self.input_stages != 2
            or self.acc_groups != 1
            or self.input_events != "split"
            or plan.get("interleave_cd")
            or plan.get("last_use")
            or self.handoff
            or self.pin_first_a
            or self.direct_cd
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
        if self.input_stages == 3 and plan["banks"] not in ("split", "colored"):
            raise ValueError(
                "three input stages require split or colored banks"
            )
        if (
            self.acc_groups not in (1, 2)
            or self.acc_groups * self.acc_count > 8
        ):
            raise ValueError("invalid Acc groups")
        if plan.get("interleave_cd") and self.acc_groups != 2:
            raise ValueError("interleaved C/D requires two Acc groups")
        if self.input_events not in ("split", "merged"):
            raise ValueError("invalid input events")
        if self.pin_first_a and (
            plan["banks"] != "colored"
            or not self.nm
            or not plan["resident"]
            or self.input_events != "merged"
            or self.nt < 2
        ):
            raise ValueError(
                "pinned A requires colored, merged, resident B stripes"
            )
        if self.direct_cd and (
            not plan["init"]
            or plan["inplace"]
            or plan["tn"] not in (32, 64)
            or any(
                not 0 < plan[d] <= 65536 or plan[d] % plan["t" + d]
                for d in "mn"
            )
        ):
            raise ValueError(
                "direct C/D requires separate full row-major tiles"
            )
        steps = plan["tk"] // 32
        if plan.get("last_use") and plan["groups"] != 1:
            raise ValueError("last-use loads require one M register group")
        if self.handoff and (
            not plan.get("last_use")
            or self.acc_groups != 1
            or self.input_events != "merged"
            or steps < 2
            or not 0 < self.handoff < plan["tn"] // 16
        ):
            raise ValueError("invalid per-Acc handoff configuration")
        points = (
            "drain_at",
            "prefetch_at",
            "writeback_at",
            "writeback_wait_at",
        )
        # The current tile's first MMAs precede the previous E2 arrival,
        # and its final K step moves to the next iteration or the epilogue.
        limit = self.acc_count * (steps - bool(self.handoff))
        if not all(self.handoff < plan.get(k, 0) <= limit for k in points):
            raise ValueError("independent issue point outside MMA range")
        if self.input_stages == 2 and plan["prefetch_at"] < plan["drain_at"]:
            raise ValueError("DMA before E2 acknowledgement")
        if plan["writeback_at"] < max(
            plan["drain_at"], plan["writeback_wait_at"]
        ):
            raise ValueError("writeback before E2 or E3 acknowledgement")
        self.slots = {
            (s["role"], s["slot"]): s["addr"] for s in plan["resources"]["spm"]
        }
        if (self.pin_first_a and ("A", 3) not in self.slots) or any(
            (role, slot) not in self.slots
            for role in "ABCD"
            for slot in range(2 if role == "D" else self.input_stages)
        ):
            raise ValueError("incomplete physical slot allocation")

    def slot_base(self, role, tile):
        """Single-panel inputs rotate by tile or, if resident, by stripe."""
        if self.pin_first_a and role == "A" and tile % self.mt == 0:
            return self.slots["A", 3]
        if role == self.stationary and self.plan["resident"]:
            tile //= self.mt if self.nm else self.nt
        slot = tile % (2 if role == "D" else self.input_stages)
        return self.slots[role, slot]

    def readers(self, role, m, panel=None):
        """Number of physical reads of one SPM generation, across all tiles."""
        if self.vector_add and role in ("C", "P"):
            return self.cd_bytes // (256 * 4)
        if role == "C":
            return self.acc_count
        if role == "D":
            return 1
        # One load per 16x32 operand, shared by the MMAs for that slice.
        loads = (self.plan["tm" if role == "A" else "tn"] // 16) * (
            self.plan["tk"] // 32
        )
        if self.pin_first_a and role == "A" and m == 0:
            return loads * self.nt
        if self.plan["resident"] and role == self.stationary:
            if self.carry_b and role == "B":
                # At odd row boundaries reuse the last K slice, at even ones K0.
                skipped = {3: self.mt // 2, 0: (self.mt - 1) // 2}
                return loads * self.mt - 4 * skipped.get(panel, 0)
            return loads * (self.mt if self.nm else self.nt)
        return loads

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

    def panel_at(self, insn):
        """Resolve a matrix operand from the physical panel slot it reads."""
        role = insn["role"]
        size = self.plan["tm" if role == "A" else "tn"] * self.plan["tk"]
        for panel in range(self.panels):
            offset = insn["addr"] - self.slots[role, panel]
            if 0 <= offset < size:
                return panel
        raise ValueError("load outside panel allocation")

    def check_registers(self, owners, operands, insn, tile):
        """Follow M generations and each Acc's K position in RVM order."""
        reg = insn["reg"]
        tk = self.plan["tk"]
        row, col = divmod(reg - self.acc_base(tile), self.plan["tn"] // 16)
        if self.vector_add and insn["op"] == "rvm.mul":
            if reg in owners or not 8 <= reg < 16:
                raise ValueError("Acc overwrite before previous store")
            owners[reg] = tile, 0
        if insn["op"] in ("rvm.mma", "rvm.mul"):
            owner, k = owners.get(reg, (None, None))
            if owner != tile:
                raise ValueError("MMA uses wrong Acc generation")
            for key, role, index in (("lhs", "A", row), ("rhs", "B", col)):
                m, n = self.coordinates(tile)
                logical = (
                    self.plan["k"] - 32 - k if self.carry_b and m % 2 else k
                )
                offset = 16 * index * tk + logical % tk
                source = tile
                if self.carry_b and role == "B" and m and not k:
                    source -= 1
                if operands.get(insn[key]) != (
                    source,
                    role,
                    logical // tk,
                    offset,
                ):
                    raise ValueError("MMA uses stale M operand or wrong K step")
            owners[reg] = tile, k + 32
            return
        role = insn["role"]
        panel = 0
        if self.vector_add:
            if role in ("A", "B"):
                if self.overlap:
                    panel = self.panel_at(insn)
                    base = self.slots[role, panel]
                else:
                    base = self.slot_base(role, tile)
                if not 0 <= reg < 8 or insn["stride"] != tk:
                    raise ValueError(
                        "invalid overlap operand register or stride"
                    )
            elif insn["op"] != "rvm.store" or role != "D":
                raise ValueError("invalid matrix access in overlap program")
            else:
                base = self.slots["P", 0]
        else:
            base = self.slot_base(role, tile)
        offset = insn["addr"] - base
        if role in ("A", "B"):
            if self.carry_b:
                m, n = self.coordinates(tile)
                panel = self.panel_slot(role, panel, m, n)
            operands[reg] = tile, role, panel, offset
            return
        if offset != 64 * (row * self.plan["tn"] + col):
            raise ValueError("wrong Acc microtile address")
        if role == "C":
            if reg in owners:
                raise ValueError("Acc overwrite before previous store")
            owners[reg] = tile, 0
        elif owners.pop(reg, None) != (
            tile,
            self.plan["k"] if self.overlap else tk,
        ):
            raise ValueError("store uses wrong or incomplete Acc generation")

    def panel_slot(self, role, panel, m, n):
        """Map logical to physical panel or vice versa (involution)."""
        if self.carry_b and role == "A" and m % 2:
            return panel ^ 3
        if self.carry_b and role == "B" and self.mt % 2 == 0 and n % 2:
            return panel ^ 2
        return panel

    def dma_event(self, desc, panel=0):
        if self.vector_add:
            group = panel // self.panels_per_group
            return (group, group, 3 if self.join_c_product else 5, 2)[desc]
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
        if self.vector_c:
            if insn["op"] == "rvm.store":
                return insn
            if insn["op"] == "rvv.add":
                shift = (tile % 2) * self.cd_bytes
                return dict(insn, addr=addr + shift, rhs=insn["rhs"] + shift)
        role = insn["role"]
        if self.independent:
            # Static addresses refer to slot zero. Use the allocated bases
            # independently: colored A/C and B rotate in opposite directions.
            offset = addr - self.slots[role, 0]
            return dict(insn, addr=self.slot_base(role, tile) + offset)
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
        # A(0) was loaded once in the prologue. On later stripe boundaries
        # this replaces the omission of resident B on interior tiles.
        reuse_a = self.pin_first_a and m == 0 and n != 0
        begin = part.begin
        if self.independent and delta == 2:
            # A short reduction can finish the last tile in the other D
            # slot before observing E3(t-1). Only that handshake belongs
            # to the previous tile, including when the grid has two tiles.
            if (
                self.plan.get("gemm_schedule") == "auto"
                and self.handoff
                and begin < part.end
                and self.program[begin]["op"] == "rvm.mma"
            ):
                for op in ("rvm.mma", "rvm.store"):
                    for _ in range(self.acc_count):
                        if begin >= part.end or self.program[begin]["op"] != op:
                            raise ValueError("incomplete final Acc handoff")
                        yield (
                            begin,
                            m,
                            n,
                            self.rotate(self.program[begin], tile, outer),
                        )
                        begin += 1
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
                if (insn["first"] and inner) or (
                    reuse_a and insn["role"] == "A"
                ):
                    continue
            elif op == "event.wait" and insn["first"] and (inner or reuse_a):
                # All panels of the resident operand are already live.
                skipped = self.panels_per_group if self.overlap else 1
                insn = dict(insn, count=insn["count"] - skipped)
            if self.carry_b and insn["role"] in ("A", "B"):
                role = insn["role"]
                if op == "dma.load":
                    panel = insn["panel"]
                    slot = self.panel_slot(role, panel, m, n)
                    if role == "A":
                        insn = dict(insn, panel=slot)
                    else:
                        insn = dict(insn, addr=self.slots[role, slot])
                elif op == "rvm.load":
                    if role == "B" and delta == 1 and m:
                        continue
                    original = self.panel_at(insn)
                    offset = insn["addr"] - self.slots[role, original]
                    panel = 3 - original if m % 2 else original
                    slot = self.panel_slot(role, panel, m, n)
                    if m % 2:
                        tk = self.plan["tk"]
                        offset ^= tk - 32
                    insn = dict(insn, addr=self.slots[role, slot] + offset)
            if self.cross and not self.overlap:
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
        operands = {}
        for tile in range(self.total):
            for step in self.iteration(tile):
                _, m, n, insn = step
                if (self.independent or self.vector_add) and insn["op"] in (
                    "rvm.load",
                    "rvm.store",
                    "rvm.mma",
                    "rvm.mul",
                ):
                    self.check_registers(
                        owners, operands, insn, self.ordinal(m, n)
                    )
                yield step
        if owners:
            raise ValueError("live Acc generation at program exit")


def dynamic_issues(plan):
    """Expand the full E6 submission stream in order, with no marker ops."""
    yield from Program(plan)
