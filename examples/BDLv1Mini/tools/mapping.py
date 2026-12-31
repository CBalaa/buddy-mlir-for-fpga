# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Compare one verified ARef schedule with its offline BDL timing replay.

Projection is by intersection of half-open M, N and K intervals. The K
partition, output tiling, traversal and reuse groups may all change. Keep
IDs from each trace so a projection can be followed through both timelines.
"""

from bisect import bisect_right
from collections import Counter, defaultdict


class _Index:
    def __init__(self, ideal):
        self.tm, self.tn = ideal["tile_m"], ideal["tile_n"]
        self.panels = defaultdict(list)
        self.outputs = {}
        self.work = Counter()
        for task in ideal["tasks"]:
            kind = task["kind"]
            tile = task["m"], task["n"]
            if kind == "matmul":
                self.panels[tile].append(task)
            elif kind in ("zero", "load_c", "relu", "store"):
                self.outputs[tile, kind] = task["id"]
            if task["resource"]:
                self.work[kind] += task["work"]
        for panels in self.panels.values():
            panels.sort(key=lambda t: t["k"])

    def sources(self, task, kind):
        r0, r1, c0, c1, k0, k1 = task["region"]
        if r0 == r1 or c0 == c1:
            return
        for m in range(r0 // self.tm, (r1 - 1) // self.tm + 1):
            for n in range(c0 // self.tn, (c1 - 1) // self.tn + 1):
                tile = (m, n)
                if kind in ("zero", "load_c", "relu", "store"):
                    if (tile, kind) in self.outputs:
                        yield self.outputs[tile, kind]
                    continue
                panels = self.panels[tile]
                start = bisect_right(
                    panels, k0, key=lambda t: t["k"] + t["width"]
                )
                # Follow the consumer's source edge. A shared transfer may
                # have been issued for a different logical M or N tile.
                field = {"load_a": "input_a", "load_b": "input_b"}.get(
                    kind, "id"
                )
                for i in range(start, len(panels)):
                    if panels[i]["k"] >= k1:
                        break
                    yield panels[i][field]

    def project(self, physical, plan):
        load = {
            "A": "load_a",
            "B": "load_b",
            "C": "load_c" if plan["init"] else "zero",
        }
        compute = {
            "rvm.mma": "matmul",
            "rvv.relu": "relu",
            "dma.store": "store",
        }
        for task in physical["tasks"]:
            if "region" not in task:
                continue
            kind = (
                load[task["role"]]
                if task["kind"] == "dma.load"
                else compute[task["kind"]]
            )
            yield {
                "physical_id": task["id"],
                "role": task["role"] or kind,
                "kind": kind,
                "region": task["region"],
                "source_ids": sorted(set(self.sources(task, kind))),
            }


def analyze(ideal, physical, plan):
    """Return a JSON-ready mapping report. Missing comparisons use null."""
    source = _Index(ideal)
    im, pm = ideal["metrics"], physical["metrics"]
    target = physical["machine"]["resources"]
    actual = plan.get(
        "pipeline", "serial" if plan["mode"] == "serial" else "intra"
    )
    requested = ideal["pipeline"]
    m, n, k = (plan[axis] for axis in "mnk")
    seed = "load_c" if plan["init"] else "zero"
    expected = {
        "matrix": m * n * k,
        "vector": m * n if plan["relu"] else 0,
        "C": m * n * 4,
        "D": m * n * 4,
    }
    logical = {
        "matrix": source.work["matmul"],
        "vector": source.work["relu"],
        "C": source.work[seed],
        "D": source.work["store"],
    }
    valid = pm["valid_work"]
    dma = pm["valid_dma_bytes"]
    mapped = {
        "matrix": valid["matrix"],
        "vector": valid["vector"],
        "C": dma["C"],
        "D": dma["D"],
    }

    differences = []
    for name, unit in target.items():
        other = ideal["machine"]["resources"].get(name, {})
        for key in ("num_units", "rate", "latency", "initiation_interval"):
            if unit[key] != other.get(key):
                differences.append(f"{name}.{key}")
    if logical != expected or mapped != expected:
        reason = "useful work mismatch"
    elif differences:
        reason = "different machine costs or capacity: " + ", ".join(
            differences
        )
    elif not im["makespan"] or not pm["makespan"]:
        reason = "empty schedule"
    else:
        reason = ""
    # Scheduling is heuristic; do not clip to 1 when the mapping improves it.
    efficiency = None if reason else im["makespan"] / pm["makespan"]

    def delta(key):
        return {unit: im[key].get(unit, 0) - pm[key][unit] for unit in target}

    k_tiles = sorted(
        {
            (task["k"], task["width"])
            for task in ideal["tasks"]
            if task["kind"] == "matmul"
        }
    )
    change = (source.tm, source.tn) != (plan["tm"], plan["tn"]) or any(
        offset != i * plan["tk"] or width != min(k - offset, plan["tk"])
        for i, (offset, width) in enumerate(k_tiles)
    )
    # Repeated bytes exclude padding, so the two losses can be separated.
    # Signed deltas also capture reduced traffic when physical reuse is wider.
    unique = {"A": m * k if n else 0, "B": n * k if m else 0}
    extra = {
        role: dma[role] - source.work["load_" + role.lower()] for role in unique
    }
    return {
        "offline_estimate": True,
        "board_run": False,
        "pipeline": requested,
        "actual": actual,
        "comparable": efficiency is not None,
        "efficiency": efficiency,
        "reason": reason,
        "ideal_cycles": im["makespan"],
        "physical_cycles": pm["makespan"],
        "ideal_lower_bound": max(im["critical_path"], im["throughput_bound"]),
        "physical_lower_bound": max(
            pm["critical_path"], pm["throughput_bound"]
        ),
        "utilization_delta": delta("utilization"),
        "throughput_utilization_delta": delta("throughput_utilization"),
        "useful_work": {
            "expected": expected,
            "ideal": logical,
            "physical": mapped,
        },
        "retile": {
            "changed": change,
            "ideal_mn": [source.tm, source.tn],
            "ideal_k_widths": sorted({width for _, width in k_tiles}),
            "physical_mnk": [plan["tm"], plan["tn"], plan["tk"]],
        },
        "losses": {
            "pipeline_changed": requested != actual,
            "depth": [ideal["depth"], plan["depth"]],
            "order": [ideal["order"], plan.get("order", "nm")],
            "reuse": [ideal["reuse"], plan["resident"]],
            "padding": {
                name: pm["work"][name] - valid[name] for name in target
            },
            "reload_bytes": {
                role: dma[role] - size for role, size in unique.items()
            },
            "reload_delta_bytes": extra,
            "dispatcher_busy_cycles": pm["dispatcher_busy_cycles"],
            "stalls_nonadditive": pm["stalls"],
        },
        "projection_truncated": pm["tasks_truncated"],
        "projection": list(source.project(physical, plan)),
    }
