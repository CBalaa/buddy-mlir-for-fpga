#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Offline event timing estimate for a verified BDL issue stream.

Reconstruct the three ordered queues from the actual submission order. A
producer is always dispatched before its waiter in the BDL ABI. Consequently
a newly submitted command's release time can be computed from already known
events, without stepping through empty cycles. Earlier dispatch wins SPM bank
contention. The configuration contains hypotheses, including FIFO sizes.
Neither an unmeasured cycle estimate nor an execution on the host is a board
measurement.
"""

import argparse
import heapq
import json
from collections import Counter, deque
from pathlib import Path

from bdl_stream import Program

DEFAULT = Path(__file__).resolve().parents[1] / "machines/bdl.json"


def _configuration(config):
    machine = json.loads(DEFAULT.read_text())
    if config is None:
        return machine
    if isinstance(config, (str, Path)):
        config = json.loads(Path(config).read_text())

    def merge(base, values, path=""):
        if not isinstance(values, dict):
            raise ValueError(
                f"expected object for {path or 'physical machine'}"
            )
        for key, value in values.items():
            if key not in base:
                raise ValueError(f"unknown physical parameter {path}{key}")
            old = base[key]
            if type(old) is not type(value):
                raise ValueError(f"wrong type for {path}{key}")
            if isinstance(old, dict):
                merge(old, value, f"{path}{key}.")
                continue
            if type(old) is int:
                minimum = int(
                    key
                    not in (
                        "latency",
                        "matrix_setup",
                        "dma_setup",
                        "trace_limit",
                    )
                )
                if value < minimum or (key == "num_units" and value != 1):
                    raise ValueError(f"invalid physical parameter {path}{key}")
            base[key] = value

    merge(machine, config)
    return machine


def _ceil(a, b):
    return (a + b - 1) // b


class _Engine:
    """Queue entries are returned at issue, in-flight credits at completion."""

    def __init__(self, resource):
        self.params = resource
        self.queue = deque()
        self.inflight = []
        self.available = 0
        self.last = None
        self.busy = self.busy_until = 0
        self.max_queued = self.max_active = 0

    def accept(self, date, stalls):
        if len(self.queue) >= self.params["queue_depth"]:
            delay = max(0, self.queue[0] - date)
            stalls["fifo"] += delay
            date += delay
        if len(self.inflight) >= self.params["max_inflight"]:
            delay = max(0, self.inflight[0] - date)
            stalls["inflight"] += delay
            date += delay
        while self.queue and self.queue[0] <= date:
            self.queue.popleft()
        while self.inflight and self.inflight[0] <= date:
            heapq.heappop(self.inflight)
        return date

    def reserve(self, task, interval, useful):
        start, end = task["start"], task["end"]
        self.available = start + max(
            self.params["initiation_interval"], interval
        )
        if start > task["dispatch"]:
            self.queue.append(start)
        heapq.heappush(self.inflight, end)
        if not self.last or end >= self.last["end"]:
            self.last = task
        self.max_queued = max(self.max_queued, len(self.queue))
        self.max_active = max(self.max_active, len(self.inflight))
        if useful:
            # Issue times on this unit are monotonic; count the interval union.
            self.busy += max(0, end - max(self.busy_until, start))
            self.busy_until = max(end, self.busy_until)


class _Storage:
    """Replay logical transitions for the actual SPM slots.

    Count every matrix load, including reads by later tiles of resident
    panels. Matrix stores and the optional in-place epilogue jointly produce
    D. Empty denotes last read completion; the separate event handshake may
    postpone when the dispatcher can safely reuse the slot.
    """

    def __init__(self, plan, limit):
        self.slots = plan["resources"]["spm"]
        self.limit = limit
        self.generation = Counter()
        self.remaining = Counter()
        self.history = []
        self.truncated = False
        self.latest = {}
        self.require_drain = plan.get("event_consumer") == "rvv"
        self.pending_rvm = {}
        target = plan["target"]
        rows = plan["tm"] // target["mma_m"]
        cols = plan["tn"] // target["mma_n"]
        steps = plan["tk"] // target["mma_k"]
        self.readers = {
            "A": rows * steps,
            "B": cols * steps,
            "C": rows * cols,
            "D": 1,
        }
        if plan["resident"]:
            nm = plan.get("order", "nm") == "nm"
            self.readers["B" if nm else "A"] *= plan["resources"][
                "m_tiles" if nm else "n_tiles"
            ]

    def change(self, task, time, state):
        if task["id"] >= self.limit or len(self.history) >= self.limit:
            self.truncated = True
            return
        fields = {
            key: task[key]
            for key in ("id", "m", "n", "panel", "kind", "buffer", "generation")
        }
        self.history.append(
            dict(
                **fields,
                time=time,
                state=state,
                readers=self.remaining[task["buffer"]],
            )
        )

    def record(self, task):
        if not task["addr"]:
            return
        slot = next(
            (
                s
                for s in self.slots
                if s["addr"] <= task["addr"] < s["addr"] + s["bytes"]
            ),
            None,
        )
        if not slot:
            raise ValueError("physical SPM operand outside slot")
        role = slot["role"]
        name = role + str(slot["slot"])
        task["buffer"] = name
        task["generation"] = self.generation[name]
        op = task["kind"]
        if self.require_drain:
            if op in ("rvm.load", "rvm.store"):
                # Keep the newest access even for a shared resident slot.
                self.pending_rvm[name] = task["id"]
            elif op.startswith("dma.") and name in self.pending_rvm:
                raise ValueError("DMA before explicit RVM drain")
        if op in ("dma.load", "rvm.store"):
            if not self.remaining[name]:
                if self.latest.get(name, 0) > task["dispatch"]:
                    raise ValueError(
                        "physical slot overwrite before completion"
                    )
                self.remaining[name] = self.readers[role]
                self.change(task, task["dispatch"], "Producing")
            elif op == "dma.load":
                raise ValueError("physical slot overwritten with live readers")
            if op == "dma.load":
                self.change(task, task["end"], "Full")
        elif op in ("rvm.load", "dma.store"):
            if self.remaining[name] <= 0:
                raise ValueError("physical slot read without a producer")
            if self.remaining[name] == self.readers[role]:
                self.change(task, task["start"], "Consuming")
            self.remaining[name] -= 1
            self.latest[name] = max(self.latest.get(name, 0), task["end"])
            if not self.remaining[name]:
                self.change(task, self.latest[name], "Empty")
                self.generation[name] += 1


class _Timing:
    def __init__(self, plan, machine):
        self.plan = plan
        self.event_consumer = plan.get("event_consumer", "rvm")
        if self.event_consumer not in ("rvm", "rvv"):
            raise ValueError("unknown event consumer")
        if self.event_consumer == "rvv" and (
            plan.get("pipeline") not in ("inter", "both")
            or plan["mode"] != "double-buffer"
            or plan["relu"]
        ):
            raise ValueError(
                "RVV event consumer requires cross-tile double-buffer without ReLU"
            )
        self.defer_drain = plan.get("defer_drain", False)
        if self.defer_drain and (
            self.event_consumer != "rvv" or not 0 < plan["k"] <= plan["tk"]
        ):
            raise ValueError(
                "deferred drain requires single-panel RVV event consumption"
            )
        self.stream = Program(plan)
        self.machine = machine
        self.cost = machine["dispatcher"]
        self.engines = {
            name: _Engine(opts) for name, opts in machine["resources"].items()
        }
        self.clock = self.submission = self.count = self.critical = 0
        self.trace = []
        self.storage = _Storage(plan, machine["trace_limit"])
        self.stalls = Counter(
            fifo=0,
            inflight=0,
            dependency=0,
            engine_wait=0,
            bank=0,
            dispatcher_ack=0,
            dispatcher_fence=0,
            engine_service=0,
        )
        self.work = Counter(copy=0, matrix=0, vector=0)
        self.valid = Counter(copy=0, matrix=0, vector=0)
        self.valid_dma = Counter(A=0, B=0, C=0, D=0)
        self.banks = [[] for _ in range(plan["target"]["num_banks"])]
        self.events = {}
        self.handshake = None
        self.descriptors = {}
        self.registers = {}
        self.pending_writeback = None
        self.readers = {}
        self.inputs = {}
        self.outputs = {}
        self.latest_vector = None
        self.sync = self.mmas = 0

    def bank_time(self, task, date, cycles):
        """Reserve the earliest gap; commands already dispatched have priority."""
        target = self.plan["target"]
        index = (task["addr"] - target["engine_base"]) // target["bank_bytes"]
        if not 0 <= index < len(self.banks):
            raise ValueError("invalid physical bank address")
        task["bank"] = index
        if not self.machine["bank_conflicts"]:
            return date
        intervals = self.banks[index]
        while intervals and intervals[0][1] <= task["dispatch"]:
            intervals.pop(0)
        start, pos = date, 0
        for lo, hi in intervals:
            if start + cycles <= lo:
                break
            start = max(start, hi)
            pos += 1
        intervals.insert(pos, (start, start + cycles))
        self.stalls["bank"] += start - date
        task["bank_wait"] = start - date
        return start

    def submit(
        self,
        task,
        resource,
        deps=(),
        *,
        work=0,
        memory=0,
        extra=0,
        wait_for=(),
        barrier=False,
    ):
        """Model scalar submission, local issue, and asynchronous retirement."""
        engine = self.engines[resource]
        params = engine.params
        date = engine.accept(self.clock + extra, self.stalls)
        task.update(resource=resource, dispatch=date)
        self.clock = date + self.cost["command"]
        self.submission += extra + self.cost["command"]
        if barrier and engine.last:
            deps = [*deps, engine.last]
        task["deps"] = sorted({d["id"] for d in deps})
        eligible = max(date, engine.available)
        self.stalls["engine_service"] += eligible - date
        start = max(eligible, max((d["end"] for d in deps), default=0))
        self.stalls["dependency"] += start - eligible
        if memory:
            transfer = _ceil(memory, self.machine["spm_bytes_per_cycle"])
            start = self.bank_time(task, start, transfer)
        else:
            transfer = 0
        if wait_for:
            # WFE is local to its consumer. Clear queues behind it. E6 stalls
            # only on FIFO backpressure or on observing the clear via ACK.
            released = max(start, max(d["end"] for d in wait_for))
            task["trigger"] = released
            task["wait_for"] = [d["id"] for d in wait_for]
            self.stalls["engine_wait"] += released - start
            cycles = released - start + self.machine["event_latency"]
            interval = cycles
        elif not work and not memory:
            cycles = interval = self.machine["event_latency"]
        else:
            self.work[resource] += work
            interval = max(transfer, _ceil(work, params["rate"]))
            if resource == "vector":
                # Each vector group runs vsetvli, load, max and store on
                # E6. Charge their submission even with a very fast vector unit.
                per_group = self.cost["vector_group"]
                delivery = _ceil(work, 8) * per_group
                occupied = max(0, delivery - self.cost["command"])
                self.submission += occupied
                self.clock += occupied
                interval = max(interval, delivery)
            cycles = params["latency"] + interval
        # The dependency lower bound excludes resource stalls. WFE can
        # complete after prior work on its own engine and all arrivals.
        path = max((d["path"] for d in (*deps, *wait_for)), default=0)
        path += self.machine["event_latency"] if wait_for else cycles
        task.update(issue=start, start=start, end=start + cycles, path=path)
        engine.reserve(task, interval, bool(work))

    def scalar(self, task, deps=(), stall=None):
        date = self.clock
        start = max(date, max((d["end"] for d in deps), default=0))
        if stall:
            self.stalls[f"dispatcher_{stall}"] += start - date
        cost = self.cost[stall or "command"]
        self.clock = start + cost
        self.submission += cost
        task.update(
            resource="dispatcher",
            dispatch=date,
            issue=date,
            start=start,
            end=self.clock,
            deps=[d["id"] for d in deps],
            path=max((d["path"] for d in deps), default=0) + cost,
        )

    def event(self, task, insn):
        op, eid = task["kind"], insn["id"]
        task["event"] = eid
        vector = self.event_consumer == "rvv"
        consumer = "vector" if vector else "matrix"
        if vector and op.startswith("event."):
            task["consumer"] = "rvv"
        if op == "event.bind":
            if eid in self.events:
                raise ValueError("event rebound before unbind")
            self.scalar(task)
            self.events[eid] = {"bind": task, "arrivals": []}
            return
        event = self.events.get(eid)
        if not event:
            raise ValueError("unbound physical event")
        if self.stream.independent and (
            event["bind"]["m"],
            event["bind"]["n"],
        ) != (task["m"], task["n"]):
            raise ValueError("wrong event tile")
        if op == "rvm.arrive":
            if eid != 2:
                raise ValueError("wrong RVM drain event")
            if event["arrivals"]:
                raise ValueError("duplicate RVM drain")
            self.submit(task, "matrix", [event["bind"]], barrier=True)
            event["arrivals"].append(task)
            if not self.defer_drain:
                self.handshake = ("event.wait", eid)
        elif op == "event.wait":
            if not event["arrivals"] or len(event["arrivals"]) != insn["count"]:
                raise ValueError("physical wait deadlock or wrong event count")
            self.sync += 1
            self.submit(
                task, consumer, barrier=True, wait_for=event["arrivals"]
            )
            event["wait"] = task
            self.handshake = ("event.clear", eid)
        elif op == "event.clear" and "wait" in event:
            self.submit(task, consumer, [event["wait"]])
            event["clear"] = task
            self.handshake = ("event.ack", eid)
        elif op == "event.ack" and "clear" in event:
            if vector:
                # v.inquire writes a GPR. Unbind consumes that response
                # through a scalar shift, so E6 cannot pass this point.
                self.submit(task, consumer, [event["clear"]])
                delay = max(0, task["end"] - self.clock)
                self.stalls["dispatcher_ack"] += delay
                self.clock += delay + self.cost["ack"]
                self.submission += self.cost["ack"]
                task["shift_end"] = self.clock
                if eid == 2:
                    # The arrival bounds this drain. Later reads may
                    # already be using the same resident slot.
                    arrival = event["arrivals"][0]
                    if (arrival["m"], arrival["n"]) != (task["m"], task["n"]):
                        raise ValueError("wrong RVM drain tile")
                    self.storage.pending_rvm = {
                        slot: last
                        for slot, last in self.storage.pending_rvm.items()
                        if last > arrival["id"]
                    }
            else:
                self.scalar(task, [event["clear"]], "ack")
            event["ack"] = task
            self.handshake = ("event.unbind", eid)
        elif op == "event.unbind" and "ack" in event:
            self.scalar(task, [event["ack"]])
            if vector:
                task["path"] += self.cost["ack"]
            del self.events[eid]
            if eid == 3:
                self.pending_writeback = None
            self.handshake = None
            self.descriptors = {
                d: ev for d, ev in self.descriptors.items() if ev != eid
            }
        else:
            raise ValueError(f"incomplete physical handshake at {op}")

    def dma(self, task, insn, tile):
        eid, desc = insn["id"], insn["desc"]
        if not 0 <= desc < 4 or eid != self.stream.dma_event(desc):
            raise ValueError("wrong DMA event")
        if self.stream.needs_drain(desc) and self.events.get(2, {}).get(
            "arrivals"
        ):
            raise ValueError("DMA before E2 acknowledgement")
        if desc in self.descriptors or eid not in self.events:
            raise ValueError("busy DMA descriptor or unbound event")
        self.descriptors[desc] = eid
        event = self.events[eid]
        if (
            self.stream.independent
            and (event["bind"]["m"], event["bind"]["n"]) != tile
        ):
            raise ValueError("wrong DMA event tile")
        tm, tn, tk = (self.plan[name] for name in ("tm", "tn", "tk"))
        size = (tm * tk, tn * tk, tm * tn * 4, tm * tn * 4)[desc]
        task.update(event=eid, desc=desc, bytes=size)
        deps = [event["bind"]]
        if desc == 3:
            writers = self.outputs.pop(tile, None)
            if not writers or (
                self.stream.independent
                and (
                    len(writers) != self.stream.acc_count
                    or min(t["addr"] for t in writers) != task["addr"]
                )
            ):
                raise ValueError(
                    "DMA writeback without complete output generation"
                )
            self.pending_writeback = task
            writer = max(writers, key=lambda t: t["end"])
            self.storage.change(writer, writer["end"], "Full")
            deps.extend(writers)
        else:
            task["panel"] = insn["panel"] if desc < 2 else -1
            self.inputs[task["addr"]] = task
        self.submit(
            task,
            "copy",
            deps,
            work=size,
            memory=size,
            extra=self.cost["dma_setup"],
        )
        event["arrivals"].append(task)

    def region(self, task):
        """Valid half-open coordinates covered by a payload instruction.

        A resident transfer serves every consumer in a stripe. Count its
        bytes once, regardless of how many source tasks it subsumes.
        """
        p = self.plan
        m, n, k = p["m"], p["n"], p["k"]
        h, w, depth = p["tm"], p["tn"], p["tk"]
        row, col, offset = task["m"] * h, task["n"] * w, task["panel"] * depth
        if task["kind"] == "rvm.mma":
            target = p["target"]
            h, w, depth = target["mma_m"], target["mma_n"], target["mma_k"]
            a = self.registers[task["lhs"]]
            b = self.registers[task["rhs"]]
            if a["offset"] != b["offset"]:
                raise ValueError("inconsistent physical K slice")
            row += a["line"]
            col += b["line"]
            offset += a["offset"]
        elif p["resident"] and task["role"] in ("A", "B"):
            if task["role"] == "A" and p.get("order", "nm") == "mn":
                col, w = 0, n
            elif task["role"] == "B" and p.get("order", "nm") == "nm":
                row, h = 0, m
        r0, r1 = min(m, row), min(m, row + h)
        c0, c1 = min(n, col), min(n, col + w)
        k0, k1 = (
            (min(k, offset), min(k, offset + depth)) if offset >= 0 else (0, 0)
        )
        task["region"] = [r0, r1, c0, c1, k0, k1]
        rows, cols, steps = r1 - r0, c1 - c0, k1 - k0
        if task["resource"] == "matrix":
            valid = rows * cols * steps
        elif task["resource"] == "vector":
            valid = rows * cols
        else:
            role = task["role"]
            valid = {"A": rows * steps, "B": cols * steps}.get(
                role, rows * cols * 4
            )
            self.valid_dma[role] += valid
        self.valid[task["resource"]] += valid

    def matrix(self, task, insn, tile):
        op, reg = task["kind"], insn["reg"]
        task["reg"] = reg
        target = self.plan["target"]
        h, w, k = (target[key] for key in ("mma_m", "mma_n", "mma_k"))
        if op == "rvm.mma":
            regs = [insn["lhs"], insn["rhs"], reg]
            a, b, acc = (self.registers[r] for r in regs)
            if a["panel"] != b["panel"]:
                raise ValueError("physical schedule mixes K panels")
            task.update(panel=a["panel"], lhs=regs[0], rhs=regs[1])
            self.submit(task, "matrix", [a, b, acc], work=h * w * k)
            self.mmas += 1
            self.registers[reg] = task
            for src in regs[:2]:
                self.readers[src] = task
            return

        role = task["role"]
        size = {"A": h * k, "B": w * k, "C": h * w * 4, "D": h * w * 4}[role]
        task["bytes"] = size
        if op == "rvm.store":
            pending = self.pending_writeback
            if (
                pending
                and pending["addr"]
                <= task["addr"]
                < pending["addr"] + pending["bytes"]
            ):
                raise ValueError("D overwrite before E3 acknowledgement")
            self.submit(task, "matrix", [self.registers[reg]], memory=size)
            self.outputs.setdefault(tile, []).append(task)
            self.readers[reg] = task
            return
        if op != "rvm.load":
            raise ValueError(f"unknown physical issue {op}")
        source = next(
            (
                dma
                for base, dma in self.inputs.items()
                if base <= task["addr"] < base + dma["bytes"]
                and dma["role"] == role
            ),
            None,
        )
        if not source:
            raise ValueError("missing physical DMA source")
        if self.stream.independent and (
            (role != "B" and task["m"] != source["m"])
            or (role != "A" and task["n"] != source["n"])
        ):
            raise ValueError("wrong physical input generation")
        task["panel"] = source["panel"]
        if role in ("A", "B"):
            task["line"], task["offset"] = divmod(
                task["addr"] - source["addr"], insn["stride"]
            )
        deps = [source]
        if reg in self.readers:
            deps.append(self.readers.pop(reg))
        if self.event_consumer == "rvv":
            # The descriptor may already be serving a later generation.
            # Only an unobserved arrival for this exact transfer blocks us.
            pending = self.events.get(source["event"], {})
            if source in pending.get("arrivals", ()):
                raise ValueError("matrix access before RVV DMA acknowledgement")
        self.submit(task, "matrix", deps, memory=size)
        self.registers[reg] = task

    def run(self):
        for pc, m, n, insn in self.stream:
            op = insn["op"]
            if self.handshake and self.handshake != (op, insn["id"]):
                raise ValueError("interrupted physical event handshake")
            task = {
                "id": self.count,
                "pc": pc,
                "m": m,
                "n": n,
                "kind": op,
                "unit": 0,
                "panel": -1,
                "role": insn["role"],
                "addr": insn["addr"],
            }
            self.count += 1
            tile = (m, n)
            if op.startswith("event.") or op == "rvm.arrive":
                self.event(task, insn)
            elif op.startswith("dma."):
                self.dma(task, insn, tile)
            elif op == "rvm.config":
                self.submit(
                    task,
                    "matrix",
                    extra=self.cost["matrix_setup"],
                    barrier=True,
                )
                self.registers.clear()
                self.readers.clear()
            elif op == "rvv.relu":
                self.submit(
                    task,
                    "vector",
                    self.outputs[tile],
                    work=insn["count"],
                    memory=insn["count"] * 8,
                )
                self.outputs[tile] = [task]
                self.latest_vector = task
            elif op == "rvv.fence":
                if not self.latest_vector:
                    raise ValueError("RVV fence without vector work")
                deps = [self.latest_vector]
                if self.engines["matrix"].last:
                    deps.append(self.engines["matrix"].last)
                self.scalar(task, deps, "fence")
                task.update(
                    buffer=self.latest_vector["buffer"],
                    generation=self.latest_vector["generation"],
                )
                self.outputs[tile] = [task]
                self.latest_vector = None
                self.sync += 1
            else:
                self.matrix(task, insn, tile)
            self.storage.record(task)
            if op in ("dma.load", "dma.store", "rvm.mma", "rvv.relu"):
                self.region(task)
            self.critical = max(self.critical, task["path"])
            if len(self.trace) < self.machine["trace_limit"]:
                self.trace.append(task)

        if any(self.storage.remaining.values()):
            raise ValueError("physical slots retain unread generations")
        if (
            self.events
            or self.storage.pending_rvm
            or self.descriptors
            or self.outputs
            or self.latest_vector
        ):
            raise ValueError("physical program exited with outstanding work")
        for name, count in (
            ("dma_bytes", self.work["copy"]),
            ("mma", self.mmas),
            ("sync", self.sync),
        ):
            if count != self.plan["stats"][name]:
                raise ValueError(f"physical {name} differs from BDL plan")
        if any(
            e.last and e.last["end"] > self.clock for e in self.engines.values()
        ):
            raise ValueError("physical program omitted final synchronization")

        def fraction(busy):
            return busy / self.clock if self.clock else 0.0

        busy = {name: e.busy for name, e in self.engines.items()}
        metrics = {
            "offline_estimate": True,
            "board_run": False,
            "makespan": self.clock,
            "busy_cycles": busy,
            "critical_path": self.critical,
            "throughput_bound": max(
                self.submission,
                *(
                    _ceil(self.work[name], e.params["rate"])
                    for name, e in self.engines.items()
                ),
            ),
            "utilization": {k: fraction(v) for k, v in busy.items()},
            "throughput_utilization": {
                name: fraction(self.work[name] / e.params["rate"])
                for name, e in self.engines.items()
            },
            # Keep the distinction between actual engine occupancy (which
            # includes padding) and throughput delivered to valid elements.
            "valid_throughput_utilization": {
                name: fraction(self.valid[name] / e.params["rate"])
                for name, e in self.engines.items()
            },
            "dispatcher_busy_cycles": self.submission,
            "dispatcher_utilization": fraction(self.submission),
            "work": dict(self.work),
            "valid_work": dict(self.valid),
            "valid_dma_bytes": dict(self.valid_dma),
            "stalls": dict(self.stalls),
            "peak_queued": {
                name: e.max_queued for name, e in self.engines.items()
            },
            "peak_inflight": {
                name: e.max_active for name, e in self.engines.items()
            },
            "task_count": self.count,
            "tasks_truncated": self.count > len(self.trace),
            "dma_bytes": self.work["copy"],
            "mma": self.mmas,
            "sync": self.sync,
        }
        return {
            "machine": self.machine,
            "tasks": self.trace,
            "metrics": metrics,
            "spm": self.storage.slots,
            "states": self.storage.history,
            "states_truncated": self.storage.truncated,
        }


def simulate(plan, config=None):
    """Replay one verified plan. Config accepts a path or a partial JSON object."""
    return _Timing(plan, _configuration(config)).run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--machine", type=Path)
    args = parser.parse_args()
    print(json.dumps(simulate(json.loads(args.plan.read_text()), args.machine)))
