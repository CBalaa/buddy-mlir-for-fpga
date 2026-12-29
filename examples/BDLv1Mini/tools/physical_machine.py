# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Patch15 instruction timing hypotheses. Never authorize a physical schedule.

Input is the *issued order* of a validated kernel or a bounded probe interval.
All producers must precede their waiters, including autonomous external events.
Thus finish times can be reserved ahead of time without a cycle-stepping loop.
Intervals are half open. Retirement frees E6 credit, never a data dependency.
"""

import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "machines/bdl-v2.json"
MEMORY = {"m.load", "m.store", "v.load", "v.store", "dma.load", "dma.store"}
ARRIVE = {"m.arrive", "v.arrive", "dma.load", "dma.store"}
WAIT = {"m.wfe", "v.wfe"}
ACK = {"m.csr", "v.inquire"}
CONTROL = WAIT | ACK | {"m.clear", "v.clear", "m.arrive", "v.arrive"}
SCALAR = {
    "scalar",
    "branch",
    "event.bind",
    "event.unbind",
    "dma.prepare",
    "dma.event",
    "fence",
}
SUPPORTED = (
    MEMORY
    | CONTROL
    | SCALAR
    | {"m.config", "m.mma", "v.setvl", "v.max", "v.add"}
)


def configuration(config=None):
    params = json.loads(DEFAULT.read_text())
    if config is None:
        return params
    if isinstance(config, (str, Path)):
        config = json.loads(Path(config).read_text())
    if not isinstance(config, dict):
        raise ValueError("expected a V2 machine object")
    for key, value in config.items():
        if key not in params or type(value) is not type(params[key]):
            raise ValueError(f"unknown or mistyped V2 parameter {key}")
        if type(value) is int and value < int(
            key not in {"dma_latency", "event_latency", "matrix_load_tail"}
        ):
            raise ValueError(f"invalid V2 parameter {key}")
        if key.endswith("_completed") and value not in (
            "accept",
            "dispatch",
            "start",
            "finish",
        ):
            raise ValueError(f"invalid Completed stage for {key}")
        if key == "matrix_completed" and value == "accept":
            raise ValueError("matrix Completed must wait for dispatch")
        params[key] = value
    return params


def _cycles(work, rate):
    if type(work) is not int or work <= 0:
        raise ValueError("expected positive instruction work")
    return (work + rate - 1) // rate


class _Queue:
    """Ordered credits released at a stage boundary, e.g. RVM dispatch."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.releases = deque()
        self.peak = 0

    def available(self):
        if len(self.releases) == self.capacity:
            return self.releases[0]
        return 0

    def put(self, at, release):
        while self.releases and self.releases[0] <= at:
            self.releases.popleft()
        if release > at:
            self.releases.append(release)
            self.peak = max(self.peak, len(self.releases))


class _Events:
    """Track explicit generations. Probes may start or end mid-protocol."""

    def __init__(self, arrivals, complete):
        self.complete = complete
        self.arrivals = defaultdict(list)
        self.bound = set()
        self.wait = {}
        self.clear = {}
        self.ack = {}
        self.generation = Counter()
        self.unbound = Counter()
        self.master = None
        for e, dates in (arrivals or {}).items():
            if (
                type(e) is not int
                or not 0 <= e < 64
                or any(type(t) is not int or t < 0 for t in dates)
            ):
                raise ValueError("invalid external arrival")
            self.arrivals[e] = list(dates)

    def observe(self, i):
        op = i["op"]
        e = i.get("event")
        if e is None and op in ACK and not self.complete:
            return
        if op not in CONTROL | ARRIVE | {
            "event.bind",
            "event.unbind",
            "dma.event",
        }:
            return
        if type(e) is not int or not 0 <= e < 64:
            raise ValueError("missing or out-of-range Event ID")
        i["generation"] = self.generation[e]
        if self.complete and op != "event.bind" and e not in self.bound:
            raise ValueError(f"{op} on unbound Event E{e}")
        if op == "v.inquire":
            self.master = e, self.generation[e]
            if i.get("master"):
                # A query with rd=x0 only selects the producer master.
                return
        if op == "event.bind":
            if e in self.bound or self.arrivals[e]:
                raise ValueError("Event rebound before unbind")
            self.bound.add(e)
        elif op in ARRIVE:
            if (
                op == "v.arrive"
                and self.complete
                and self.master != (e, self.generation[e])
            ):
                raise ValueError("v.arrive without matching v.inquire")
            if e in self.wait:
                raise ValueError("arrival after Event wait")
            self.arrivals[e].append(i["event_time"])
        elif op in WAIT:
            if (
                e in self.wait
                or not self.arrivals[e]
                or type(i.get("count", 1)) is not int
                or len(self.arrivals[e]) != i.get("count", 1)
            ):
                raise ValueError(
                    "Event wait has wrong count or a future producer"
                )
            i["event_time"] = max(self.arrivals[e])
            self.wait[e] = i
        elif op.endswith(".clear"):
            if (
                e in self.clear
                or e not in self.wait
                or self.wait[e]["op"][0] != op[0]
            ):
                raise ValueError("unmatched Event clear")
            self.clear[e] = i
        elif op in ACK:
            # A standalone CSR or a query of an unrelated event is legal
            # in a probe. Only a matching clear supplies an ACK.
            if (
                e in self.clear
                and self.clear[e]["op"][0] == op[0]
                and e not in self.ack
            ):
                self.ack[e] = i
            elif self.complete:
                raise ValueError(
                    "missing clear or mismatched Event acknowledgement"
                )
        elif op == "event.unbind":
            if e not in self.ack or i["issue"] < self.ack[e]["finish"]:
                raise ValueError("Event unbind before matching acknowledgement")
            self.bound.discard(e)
            self.unbound[e] = i["finish"]
            for table in (self.wait, self.clear, self.ack, self.arrivals):
                del table[e]
            self.generation[e] += 1


class _Resources:
    """Execution ports, register scoreboard and SPM reservations."""

    def __init__(self, config):
        self.p = config
        self.free = Counter()
        self.busy = Counter()
        self.read = Counter()
        self.write = Counter()
        self.banks = defaultdict(list)
        self.queues = {
            unit: _Queue(config[key])
            for unit, key in (
                ("dma.load", "dma_inflight"),
                ("dma.store", "dma_inflight"),
                ("m.load", "matrix_memory_queue"),
                ("m.store", "matrix_memory_queue"),
                ("m.mma", "matrix_execution_queue"),
            )
        }

    def unit(self, op):
        if op == "dma.store" and not self.p["separate_dma_directions"]:
            return "dma.load"
        if op == "m.store" and not self.p["separate_matrix_directions"]:
            return "m.load"
        if op in ("v.load", "v.store"):
            return "v.lsu"
        if op in ("v.add", "v.max"):
            return "v.alu"
        return op

    def data(self, i, stalls):
        op = i["op"]
        unit = self.unit(op)
        i["unit"] = unit
        domain = op[0]
        dest = i.get("reg")
        reads = []
        writes = []
        if op in ("m.load", "v.load"):
            writes = [dest]
        elif op in ("m.store", "v.store"):
            reads = [dest]
        elif op == "m.mma":
            reads = [i["lhs"], i["rhs"]]
            if not i.get("overwrite"):
                reads.append(dest)
            writes = [dest]
        elif op in ("v.add", "v.max"):
            reads = [i.get("lhs", dest)]
            if "rhs" in i:
                reads.append(i["rhs"])
            writes = [dest]
        earliest = max(i["dispatch"], self.free[unit])
        start = earliest
        for reg in reads + writes:
            start = max(start, self.write[domain, reg])
        for reg in writes:
            start = max(start, self.read[domain, reg])
        stalls["register_dependency"] += start - earliest
        if op in MEMORY:
            rate = {
                "m": "matrix_memory_rate",
                "v": "vector_memory_rate",
                "d": "dma_rate",
            }[domain]
            length = _cycles(i["bytes"], self.p[rate])
            if domain == "d":
                length += self.p["dma_latency"]
            bank = (i["addr"] >> 16) & 3
            i["bank"] = bank
            if self.p["bank_conflicts"]:
                # Older instruction wins on overlap. A later independent
                # access can still fit into the gap before a reservation.
                slots = self.banks[bank]
                before = start
                index = 0
                for left, right in slots:
                    if start + length <= left:
                        break
                    start = max(start, right)
                    index += 1
                stalls["bank_conflict"] += start - before
                slots.insert(index, (start, start + length))
                while slots and slots[0][1] <= i["issue"]:
                    slots.pop(0)
        elif op == "m.mma":
            length = _cycles(i["work"], self.p["matrix_macs"])
        elif op in ("v.add", "v.max"):
            length = _cycles(i["work"], self.p["vector_elements"])
        else:
            length = 1
        # The port can accept another operation before the result is ready.
        self.free[unit] = start + length
        finish = self.free[unit]
        if op == "m.mma":
            # A chain on the same Acc measures 36 cycles per dependent MMA.
            finish = max(finish, start + self.p["mma_latency"])
            i["port_free"] = self.free[unit]
        elif op == "m.load" and self.p["matrix_load_tail"]:
            # The tail delays the register write and prefix completion.
            # The SPM bank reservation ends with the transfer.
            i["port_free"] = finish
            finish += self.p["matrix_load_tail"]
        self.busy[unit] += length
        for reg in reads:
            read_end = self.free[unit] if op == "m.mma" else finish
            self.read[domain, reg] = max(self.read[domain, reg], read_end)
        for reg in writes:
            self.write[domain, reg] = finish
        if unit in self.queues:
            self.queues[unit].put(
                i["dispatch"], finish if domain == "d" else start
            )
        i.update(start=start, finish=finish)


class _Machine:
    def __init__(self, params, arrivals, complete=False):
        self.p = params
        self.events = _Events(arrivals, complete)
        self.port = _Resources(params)
        self.queues = {
            "rvm": _Queue(params["rvm_fifo"]),
            "rvv": _Queue(params["rvv_fifo"]),
            "dma": _Queue(params["dma_fifo"]),
        }
        self.window = _Queue(params["advance_window"])
        self.decoder = _Queue(params["rvv_decoder"])
        self.next_decode = 0
        self.dispatch = Counter()
        self.finish = Counter()
        self.gprs = Counter()
        self.stalls = Counter(
            e6_window=0,
            rvm_fifo=0,
            rvv_fifo=0,
            dma_fifo=0,
            rvm_drain=0,
            rvv_drain=0,
            rvv_memory=0,
            event_wait=0,
            scalar_ack=0,
            bank_conflict=0,
            register_dependency=0,
            operands=0,
            fence=0,
        )
        self.issued = self.next_cycle = self.retire = self.matrix_pending = 0
        self.vector_memory_pending = self.vector_memory_gate = 0
        self.vector_control = 0
        self.prefix = {}
        self.barrier = 0
        self.reason = "scalar_ack"

    def _issue(self, i, engine):
        op = i["op"]
        clock = self.next_cycle

        def block(until, reason):
            nonlocal clock
            if until > clock:
                self.stalls[reason] += until - clock
                local = i.setdefault("stalls", {})
                local[reason] = local.get(reason, 0) + until - clock
                clock = until

        block(self.barrier, self.reason)
        # Count even the younger instructions that have already completed.
        block(self.window.available(), "e6_window")
        for src in i.get("src", ()):
            block(self.gprs[src], "operands")
        if op == "m.csr":
            block(self.matrix_pending, "scalar_ack")
        if op in ("v.load", "v.store") and self.p["rvv_memory_gate"]:
            block(
                max(self.matrix_pending, self.vector_memory_gate), "rvv_memory"
            )
        if op == "event.bind":
            block(self.events.unbound[i.get("event")], "event_rebind")
        if engine:
            block(self.queues[engine].available(), engine + "_fifo")
        if clock > self.next_cycle:
            self.issued = 0
        self.issued += 1
        self.next_cycle = clock
        if self.issued == self.p["issue_width"]:
            self.next_cycle += 1
            self.issued = 0
        i.update(
            issue=clock,
            accept=clock,
            dispatch=clock,
            start=clock,
            finish=clock + 1,
            event_time=None,
            engine=engine or "e6",
        )

    def _dispatch(self, i, engine):
        op = i["op"]
        ready = max(i["accept"], self.dispatch[engine])
        if engine == "rvv":
            # A long local wait can fill the decoded-result queue first,
            # then VIB. The decoder's exact pipeline latency is unknown.
            decode = max(
                i["accept"], self.next_decode, self.decoder.available()
            )
            i["decode"] = decode
            self.next_decode = decode + 1
            ready = max(ready, decode)
            self.decoder.put(decode, ready)
        unit = self.port.unit(op)
        if unit in self.port.queues:
            ready = max(ready, self.port.queues[unit].available())
        self.queues[engine].put(i["accept"], i.get("decode", ready))
        i["dispatch"] = ready
        self.dispatch[engine] = ready + 1
        # Keep queue and execution delays separate from E6 issue stalls.
        delays = Counter()
        if op in CONTROL:
            i["unit"] = engine + ".control"
            # Vector event commands are ordered. Only v.arrive includes
            # the completion of earlier vector arithmetic and memory in
            # that dependency. A v.wfe can arm while they are in flight.
            if engine == "rvv" and op != "v.arrive":
                start = max(ready, self.vector_control)
            else:
                start = max(ready, self.finish[engine])
            if op in WAIT:
                delays["event_wait"] = max(0, i["event_time"] - start)
                i["finish"] = max(start, i["event_time"]) + 1
            else:
                i["finish"] = start + 1
            i["start"] = start
            if engine == "rvv":
                self.vector_control = i["finish"]
            if op in ARRIVE:
                i["covers_through"] = self.prefix.get(engine)
            if op not in ("m.arrive", "v.arrive") or (
                op == "m.arrive" and self.p["drain_on_arrive"]
            ):
                self.dispatch[engine] = i["finish"]
                delays[engine + "_drain"] = start - ready
            else:
                # Publication waits for a prefix even if younger work can
                # dispatch. This interval is not a dispatch stall.
                i["arrive_pending"] = start - ready
        else:
            self.port.data(i, delays)
            self.prefix[engine] = i["sequence"]
        if +delays:
            i["resource_delays"] = dict(+delays)
            self.stalls.update(delays)
        self.finish[engine] = max(self.finish[engine], i["finish"])

    def _response(self, i, engine):
        op = i["op"]
        # WFE relinquishes its CPU credit while blocking local dispatch.
        if (op in ACK and not i.get("master")) or op == "fence":
            completed = i["finish"]
            self.barrier = completed
            self.reason = "fence" if op == "fence" else "scalar_ack"
        elif engine == "rvm":
            stage = "dispatch" if op == "m.wfe" else self.p["matrix_completed"]
            completed = i[stage] + int(stage != "finish")
        elif engine == "dma":
            stage = self.p["dma_completed"]
            completed = i[stage] + int(stage != "finish")
        elif engine == "rvv" and op not in ("v.load", "v.store", "v.setvl"):
            completed = i["accept"] + 1
        else:
            completed = i["finish"]
        # Patch15 probes: consecutive vector memory ops can advance past a
        # local wait. An intervening vector ALU op gates the next LSU group.
        # Scalar nops do not. This is an estimate, not an ordering primitive.
        if op in ("v.load", "v.store"):
            self.vector_memory_pending = max(
                self.vector_memory_pending, i["dispatch"]
            )
        elif op in ("v.max", "v.add"):
            self.vector_memory_gate = self.vector_memory_pending
        if engine == "rvm":
            self.matrix_pending = max(self.matrix_pending, completed)
        if i.get("dst") and i["dst"] != "zero":
            self.gprs[i["dst"]] = completed
        self.retire = max(self.retire, completed)
        i.update(completed=completed, retire=self.retire)
        self.window.put(i["issue"], self.retire)
        i["outstanding"] = len(self.window.releases)

    def step(self, seq, insn):
        i = dict(insn, sequence=seq)
        op = i["op"]
        if op not in SUPPORTED:
            raise ValueError(f"unknown E6 instruction {op}")
        engine = (
            None
            if op in SCALAR
            else {"m": "rvm", "v": "rvv", "d": "dma"}[op[0]]
        )
        self._issue(i, engine)
        if op not in ARRIVE:
            self.events.observe(i)
        if engine:
            self._dispatch(i, engine)
        elif op == "fence":
            i["start"] = max(i["issue"], self.finish["rvv"], self.finish["rvm"])
            i["finish"] = i["start"] + 1
        if op in ARRIVE:
            i["event_time"] = i["finish"] + self.p["event_latency"]
            self.events.observe(i)
        elif op in {"m.clear", "v.clear", "event.bind", "event.unbind"}:
            i["event_time"] = i["finish"]
        self._response(i, engine)
        return i

    def metrics(self, rows):
        cycles = max(
            (max(i["finish"], i["retire"], i["event_time"] or 0) for i in rows),
            default=0,
        )
        count = Counter(i["op"] for i in rows)
        denominator = max(cycles, 1)
        return {
            "cycles": cycles,
            "instructions": len(rows),
            "compressed": sum(bool(i.get("compressed")) for i in rows),
            "counts": count,
            "dma_bytes": sum(
                i["bytes"] for i in rows if i["op"] in ("dma.load", "dma.store")
            ),
            "mma": count["m.mma"],
            "sync": count["v.wfe"] + count["m.wfe"] + count["fence"],
            "e6_issue_utilization": len(rows)
            / (denominator * self.p["issue_width"]),
            "unit_busy_cycles": self.port.busy,
            "unit_utilization": {
                unit: busy / denominator
                for unit, busy in self.port.busy.items()
            },
            "peak_outstanding": self.window.peak,
            "peak_queued": {
                **{engine: q.peak for engine, q in self.queues.items()},
                "rvv_decoder": self.decoder.peak,
            },
            "arrive_pending": sum(i.get("arrive_pending", 0) for i in rows),
            "stalls": self.stalls,
        }


def simulate_stream(stream, config=None, *, arrivals=None, complete=False):
    """Time a dynamic sequence, optionally with independent external arrivals."""
    p = configuration(config)
    machine = _Machine(p, arrivals, complete)
    rows = [machine.step(seq, i) for seq, i in enumerate(stream)]
    if complete and (machine.events.bound or machine.events.arrivals):
        raise ValueError("open Event generation at end of kernel")
    return {
        "offline_estimate": True,
        "model": "bdl-v2",
        "machine": p,
        "metrics": machine.metrics(rows),
        "instructions": rows,
    }


def simulate(plan, config=None, *, dump=None, spm_base=0x10000000):
    """Time a verified BDL kernel. This never replaces the BDL verifier."""
    from physical_buffers import track
    from physical_stream import expand

    stream = expand(plan, dump, spm_base=spm_base)
    result = simulate_stream(stream, config, complete=True)
    for key in ("dma_bytes", "mma", "sync"):
        if result["metrics"][key] != plan["stats"][key]:
            raise ValueError(
                f"physical instruction count differs from plan for {key}"
            )
    result["source"] = "dump" if dump else "plan"
    result["buffers"] = track(plan, result["instructions"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--dump", type=Path)
    parser.add_argument("--machine", type=Path)
    parser.add_argument(
        "--spm-base", type=lambda v: int(v, 0), default=0x10000000
    )
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    result = simulate(
        json.loads(args.plan.read_text()),
        args.machine,
        dump=args.dump,
        spm_base=args.spm_base,
    )
    if args.output:
        with args.output.open("w") as out:
            json.dump(result, out, separators=(",", ":"))
            out.write("\n")
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
