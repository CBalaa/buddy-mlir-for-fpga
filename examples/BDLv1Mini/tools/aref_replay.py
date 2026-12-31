# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Numerically replay an ideal GEMM schedule, independent of the BDL mapping.

The source tensors are the input snapshots. Each producer copies its declared
slice once, and a matrix task reads those copies by ID, even across output
tiles. Evaluate arithmetic at issue, but never make a result observable before
its end time. Ring-barrier state transitions occur at their completion time.
"""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(f"ARef replay: {message}")


@dataclass
class Slot:
    state: str = "Empty"
    generation: int = -1
    remaining: int = 0
    writes: set = field(default_factory=set)
    seeded: bool = False
    leases: dict = field(default_factory=dict)
    acquired: set = field(default_factory=set)

    def transition(self, task, loads, completed_deps):
        kind = task["kind"]
        generation = task["generation"]
        reader = task["source"]
        if kind == "reserve":
            require(self.state == "Empty", "overwrite before all returns")
            require(generation > self.generation, "stale generation")
            self.generation = generation
            self.remaining = task["readers"]
            self.acquired.clear()
            self.writes.clear()
            self.seeded = False
            require(self.remaining > 0, "missing readers")
            self.state = "Producing"
            return

        require(self.generation == generation, "wrong generation")
        if kind == "publish":
            require(
                self.state == "Producing"
                and (self.writes or self.seeded)
                and self.writes.issubset(completed_deps),
                "publication without completed writes",
            )
            self.state = "Full"
        elif kind == "acquire":
            require(
                self.state in ("Full", "Consuming")
                and self.remaining
                and reader not in self.acquired,
                "invalid reader acquisition",
            )
            self.state = "Consuming"
            self.remaining -= 1
            self.acquired.add(reader)
            self.leases[reader] = set()
        elif kind == "release":
            require(
                self.state == "Consuming"
                and reader in self.leases
                and (self.leases[reader] or self.seeded)
                and self.leases[reader].issubset(completed_deps),
                "return without a completed read",
            )
            del self.leases[reader]
            # An idle interval between two readers is still Consuming.
            if not self.remaining and not self.leases:
                for writer in self.writes:
                    loads.pop(writer, None)
                self.writes.clear()
                self.seeded = False
                self.state = "Empty"


@dataclass
class Accumulator:
    value: np.ndarray
    ready: int
    k: int = 0
    panel: int = 0
    activated: bool = False


def validate(report, plan, data, expected):
    """Return coverage after checking every scheduled task and output bit."""
    a, b, c = data
    if plan["nk"]:
        b = b.T
    tm, tn = report["tile_m"], report["tile_n"]
    m, n, k = plan["m"], plan["n"], plan["k"]
    require(tm > 0 and tn > 0, "invalid logical tile dimensions")
    result = np.empty_like(c)
    issued = {}
    closures = {}
    slots = {}
    loads = {}
    live = {}
    written = set()
    counts = Counter()
    now = 0
    events = iter(report["states"])

    def slot(event):
        return slots.setdefault((event["chunk"], event["buffer"]), Slot())

    def operand(dot, role, axis, readers):
        ref = dot["input_" + role]
        require(ref in loads, "unknown or retired operand")
        producer = issued[ref]
        require(
            producer["kind"] == "load_" + role
            and producer[axis] == dot[axis]
            and all(
                producer[key] == dot[key] for key in ("panel", "k", "width")
            ),
            "matrix operand slice mismatch",
        )
        require(
            any(ref in s.writes for s in readers), "operand outside read lease"
        )
        return loads[ref]

    for index, task in enumerate(
        sorted(report["tasks"], key=lambda t: t["sequence"])
    ):
        ident, kind = task["id"], task["kind"]
        require(
            ident not in issued and task["sequence"] == index,
            "duplicate or missing issue",
        )
        start, end = task["start"], task["end"]
        require(
            0 <= task["dispatch"] <= task["issue"] == start <= end
            and now <= start,
            "invalid issue time",
        )
        now = start
        dependencies = []
        completed_deps = set()
        for dep in task["deps"]:
            require(
                dep in issued and issued[dep]["end"] <= start,
                "unmet dependency",
            )
            dependencies.append(issued[dep])
            completed_deps.add(dep)
            completed_deps.update(closures[dep])
        issued[ident] = task
        closures[ident] = completed_deps
        counts[kind] += 1
        if kind in ("reserve", "publish", "acquire", "release"):
            target = slot(task)
            # Internal 0-cycle SPM->ACC seed copy links C's acquire/load_c into
            # ACC's publish (even when K == 0) and releases C after reading.
            if (
                kind == "acquire"
                and task["buffer"].startswith("C")
                and any(issued[d]["kind"] == "load_c" for d in completed_deps)
            ):
                target.seeded = True
            if (
                kind == "publish"
                and task["buffer"].startswith("ACC")
                and k == 0
                and plan["init"]
                and any(issued[d]["kind"] == "load_c" for d in completed_deps)
            ):
                target.seeded = True
            target.transition(task, loads, completed_deps)
            event = next(events, None)
            require(
                event is not None
                and event["id"] == ident
                and event["time"] == start == end
                and event["state"] == target.state
                and event["remaining"] == target.remaining + len(target.leases)
                and all(
                    event[key] == task[key]
                    for key in ("kind", "chunk", "buffer", "generation")
                ),
                "inconsistent buffer timeline",
            )
            continue

        if kind == "wait_store":
            require(
                any(
                    issued[d]["kind"] == "store"
                    and issued[d]["chunk"] == task["chunk"]
                    and issued[d]["buffer"] == task["buffer"]
                    and issued[d]["generation"] >= task["generation"]
                    for d in completed_deps
                ),
                "store wait without completed DMA writeback",
            )
            continue

        tile = task["m"], task["n"]
        row, col = tile[0] * tm, tile[1] * tn
        rows, cols = task["rows"], task["cols"]
        require(
            0 <= row < m
            and 0 <= col < n
            and rows == min(tm, m - row)
            and cols == min(tn, n - col),
            "invalid output slice",
        )
        mr, nr = slice(row, row + rows), slice(col, col + cols)
        if kind in ("load_a", "load_b"):
            reservations = [d for d in dependencies if d["kind"] == "reserve"]
            require(len(reservations) == 1, "load without unique writer")
            reserve = reservations[0]
            target = slot(reserve)
            require(
                target.state == "Producing"
                and target.generation == reserve["generation"],
                "load outside writer lifetime",
            )
            offset, width = task["k"], task["width"]
            require(0 <= offset < offset + width <= k, "invalid panel range")
            kr = slice(offset, offset + width)
            src = a[mr, kr] if kind == "load_a" else b[kr, nr]
            loads[ident] = src.astype(np.int32)
            target.writes.add(ident)
            continue

        require(tile not in written, "duplicate output tile")
        if kind in ("load_c", "zero"):
            require(
                tile not in live and (kind == "load_c") == plan["init"],
                "invalid seed",
            )
            for dep in dependencies:
                if dep["kind"] == "reserve":
                    seed_slot = slot(dep)
                    require(
                        seed_slot.state == "Producing"
                        and seed_slot.generation == dep["generation"],
                        "seed outside write region",
                    )
                    seed_slot.writes.add(ident)
            value = (
                c[mr, nr].copy()
                if plan["init"]
                else np.zeros((rows, cols), dtype=np.int32)
            )
            live[tile] = Accumulator(value, end)
            continue

        acc = live.get(tile)
        require(
            acc is not None and acc.ready <= start, "accumulator unavailable"
        )
        if kind == "matmul":
            require(
                acc.k == task["k"]
                and acc.panel == task["panel"]
                and not acc.activated,
                "out-of-order K panel",
            )
            readers = []
            for dep in dependencies:
                if dep["kind"] == "acquire":
                    src = slot(dep)
                    if src.state == "Consuming" and dep["source"] in src.leases:
                        require(
                            src.generation == dep["generation"],
                            "invalid read region",
                        )
                        src.leases[dep["source"]].add(ident)
                        readers.append(src)
                elif dep["kind"] == "reserve":
                    acc_slot = slot(dep)
                    require(
                        acc_slot.state == "Producing"
                        and acc_slot.generation == dep["generation"],
                        "matmul outside accumulator put region",
                    )
                    acc_slot.writes.add(ident)
            lhs = operand(task, "a", "m", readers)
            rhs = operand(task, "b", "n", readers)
            acc.value += lhs @ rhs
            acc.k += task["width"]
            acc.panel += 1
        elif kind == "relu":
            require(
                acc.k == k and plan["relu"] and not acc.activated,
                "invalid ReLU",
            )
            for dep in dependencies:
                if dep["kind"] == "acquire":
                    acc_in = slot(dep)
                    require(
                        acc_in.state == "Consuming"
                        and acc_in.generation == dep["generation"]
                        and dep["source"] in acc_in.leases,
                        "relu outside accumulator get region",
                    )
                    acc_in.leases[dep["source"]].add(ident)
                elif dep["kind"] == "reserve":
                    d_out = slot(dep)
                    require(
                        d_out.state == "Producing"
                        and d_out.generation == dep["generation"],
                        "relu outside output put region",
                    )
                    d_out.writes.add(ident)
            np.maximum(acc.value, 0, out=acc.value)
            acc.activated = True
        elif kind == "store":
            require(
                acc.k == k and acc.activated == plan["relu"],
                "incomplete output",
            )
            for dep in dependencies:
                if dep["kind"] == "acquire":
                    out_slot = slot(dep)
                    require(
                        out_slot.state == "Consuming"
                        and out_slot.generation == dep["generation"]
                        and dep["source"] in out_slot.leases,
                        "store outside output get region",
                    )
                    out_slot.leases[dep["source"]].add(ident)
            result[mr, nr] = acc.value
            written.add(tile)
            del live[tile]
        else:
            raise ValueError(f"unexpected ARef GEMM task {kind}")
        acc.ready = end

    require(next(events, None) is None, "unexpected buffer transition")
    require(
        not loads and all(s.state == "Empty" for s in slots.values()),
        "live generation at exit",
    )
    require(
        not live
        and len(written) == ((m + tm - 1) // tm) * ((n + tn - 1) // tn),
        "missing output tile",
    )
    np.testing.assert_array_equal(result, expected)
    return {
        "matched": result.size,
        "tiles": len(written),
        "tasks": len(issued),
        "counts": dict(counts),
    }
