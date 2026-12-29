# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Reconstruct SPM lifetimes from one timed, verified Buddy instruction stream.

The four states describe occupancy. Event arrivals and the observations that
authorize another engine to proceed are distinct from the memory operations.
An unresolved timestamp stays None. The CPU Completed counter cannot witness
an accelerator finishing a memory access.
"""

from collections import Counter
from dataclasses import dataclass, field


def _time(ops, key, combine=max):
    times = [op[key] for op in ops]
    return combine(times) if times and None not in times else None


@dataclass
class _Event:
    """One binding, including every DMA contributing to a counted wait."""

    arrivals: list = field(default_factory=list)
    wait: dict | None = None
    clear: dict | None = None
    ack: dict | None = None
    unbind: dict | None = None

    def observation(self, local):
        if not self.wait or self.wait["count"] != len(self.arrivals):
            return None, "missing or unmatched counted wait"
        arrival = _time(self.arrivals, "event_time")
        wake = self.wait["finish"]
        if arrival is None or wake is None or wake < arrival:
            return None, "wait does not cover all arrivals"
        if local and self.wait["op"] == "m.wfe":
            return wake, None
        if not (self.clear and self.ack and self.unbind):
            return None, "missing clear, scalar acknowledgement or unbind"
        clear = self.clear["finish"]
        ack = self.ack["finish"]
        unbind = self.unbind["issue"]
        if None in (clear, ack, unbind) or not wake <= clear <= ack <= unbind:
            return None, "scalar acknowledgement order unresolved"
        return ack, None


@dataclass
class _Proof:
    event: _Event | None = None
    source: dict | None = None

    def describe(self, record, side, finish, *, local=False):
        notes = record["notes"]
        arrival = observed = proof = None
        reason = "missing covering event or fence"
        if self.source:
            op = self.source["op"]
            if op == "fence":
                proof = "fence"
                observed = self.source["finish"]
                reason = "fence completion unresolved"
            elif self.event:
                observed, reason = self.event.observation(local)
                if op == "m.wfe":
                    # The E0 arrivals are for *other* data. Only the ordered
                    # RVM wait and its scalar handshake prove reader return.
                    proof = "merge-ab-drain"
                    if (
                        observed is not None
                        and finish is not None
                        and self.source["finish"] < finish
                    ):
                        observed = None
                        reason = "merged wait precedes reader completion"
                else:
                    proof = f"E{self.source['event']}"
                    arrival = self.source["event_time"]
                    if arrival is None or (
                        finish is not None and arrival < finish
                    ):
                        observed = None
                        reason = "event does not cover the memory operation"
        if finish is None or observed is None or observed < finish:
            if finish is None:
                reason = "memory completion unresolved"
            elif observed is not None:
                reason = "observation precedes memory completion"
            observed = None
            notes.append(f"{side} observation unproven ({reason})")
        record[f"{side}_proof"] = proof
        record[f"{side}_event_arrival"] = arrival
        owner = "consumer" if side == "ready" else "producer"
        record[f"{owner}_observed_{side}"] = observed


@dataclass
class _Generation:
    slot: dict
    index: int
    writes: list = field(default_factory=list)
    reads: list = field(default_factory=list)
    ready: _Proof = field(default_factory=_Proof)
    release: _Proof = field(default_factory=_Proof)
    vector_reads: list = field(default_factory=list)
    vector_writes: list = field(default_factory=list)
    fence: _Proof = field(default_factory=_Proof)

    def report(self):
        first = self.writes[0]
        name = self.slot["role"] + str(self.slot["slot"])
        record = dict(
            self.slot,
            buffer=name,
            generation=self.index,
            m=first["m"],
            n=first["n"],
            readers=len(self.reads),
            notes=[],
        )
        # In-place RVV ReLU reads and replaces one vector at a time. D
        # remains reserved throughout, with a separate, internal handoff.
        ready = self.ready
        written = _time(self.writes, "finish")
        if self.vector_reads or self.vector_writes:
            intermediate = {
                "write_complete": written,
                "readers": len(self.vector_reads),
                "last_read_complete": _time(self.vector_reads, "finish"),
                "notes": [],
            }
            ready.describe(intermediate, "ready", written)
            record["intermediate"] = intermediate
            ready = self.fence
            written = _time(self.vector_writes, "finish")
        read = _time(self.reads, "finish")
        record.update(
            states={
                "Producing": first["issue"],
                "Full": written,
                "Consuming": _time(self.reads, "start", min),
                "Empty": read,
            },
            write_complete=written,
            last_read_complete=read,
        )
        ready.describe(record, "ready", written, local=self.slot["role"] != "D")
        self.release.describe(record, "release", read)
        return record


def track(plan, instructions):
    """Return generations in first-write order, numbered per physical slot.

    The input is physical_stream.expand(plan) annotated with instruction
    timing. Bindings and matrix drain coverage follow program order even
    when an earlier acknowledgement is delayed into a later tile.
    """
    slots = plan["resources"]["spm"]
    generations = []
    current = {}
    counts = Counter()
    events = {}
    pending = {}
    pending_vector = {}
    vector = None
    independent = bool(plan.get("drain_at"))
    overlap = plan.get("panel_pipeline") == "overlap"

    for inst in instructions:
        op = inst["op"]
        eid = inst.get("event")
        if op == "event.bind":
            events[eid] = _Event()
        event = events.get(eid)
        if event:
            if op in ("dma.load", "dma.store", "m.arrive", "v.arrive"):
                event.arrivals.append(inst)
            elif op in ("m.wfe", "v.wfe"):
                event.wait = inst
            elif op in ("m.clear", "v.clear"):
                event.clear = inst
            elif op in ("m.csr", "v.inquire") and not inst.get("master"):
                event.ack = inst
            elif op == "event.unbind":
                event.unbind = inst
                del events[eid]

        if op in ("m.arrive", "v.arrive") or (
            op == "m.wfe" and eid == 0 and plan["mode"] == "merge-ab-drain"
        ):
            # Capture the publishing engine's prefix at arrival, not at
            # the later acknowledgement. P flows from RVM to RVV.
            prefix = pending_vector if op == "v.arrive" else pending
            for gen in prefix.values():
                writer = gen.slot["role"] == "D" or (
                    gen.slot["role"] == "P" and op == "m.arrive"
                )
                accesses = gen.writes if writer else gen.reads
                # A timed m.arrive may report a shorter proven prefix.
                # Never extend its coverage based on wall-clock proximity.
                limit = inst.get("covers_through", inst["sequence"])
                if limit is None or accesses[-1]["sequence"] > limit:
                    continue
                if writer:
                    gen.ready = _Proof(event, inst)
                else:
                    gen.release = _Proof(event, inst)
            prefix.clear()
        elif op == "fence" and vector:
            vector.fence = _Proof(source=inst)
            vector = None
        if op not in (
            "dma.load",
            "dma.store",
            "m.load",
            "m.store",
            "v.load",
            "v.store",
        ):
            continue
        slot = next(
            (
                s
                for s in slots
                if s["addr"] <= inst["addr"] < s["addr"] + s["bytes"]
            ),
            None,
        )
        if not slot or slot["role"] != inst["role"]:
            raise ValueError("SPM access does not match any physical slot")
        key = slot["addr"]
        produces = op == "m.store" or (overlap and op == "v.store")
        if op == "dma.load" or (
            produces and (key not in current or current[key].reads)
        ):
            # E2 and E3 can span different loop backedges. A short modeled
            # latency cannot substitute for observing this slot's release.
            if (independent or overlap) and key in current:
                released = current[key].release.event
                if not released or not released.unbind:
                    raise ValueError(
                        "SPM overwrite before release acknowledgement"
                        if overlap
                        else "SPM overwrite before E2/E3 acknowledgement"
                    )
            current[key] = _Generation(slot, counts[key])
            counts[key] += 1
            generations.append(current[key])
        if key not in current:
            raise ValueError("SPM consumption without a producer")
        gen = current[key]
        if (independent and op in ("m.load", "dma.store")) or (
            overlap and op in ("m.load", "v.load", "dma.store")
        ):
            ready = gen.ready.event
            if not ready or not ready.unbind:
                raise ValueError("SPM read before producer acknowledgement")
            first = gen.writes[0]
            if (slot["role"] != "B" and first["m"] != inst["m"]) or (
                slot["role"] != "A" and first["n"] != inst["n"]
            ):
                raise ValueError("SPM read from wrong generation")
        if op == "dma.load":
            gen.writes.append(inst)
            gen.ready = _Proof(event, inst)
        elif op == "dma.store":
            gen.reads.append(inst)
            gen.release = _Proof(event, inst)
        elif op == "m.store":
            gen.writes.append(inst)
            pending[key] = gen
        elif op == "m.load":
            # A resident generation can acquire new readers after earlier
            # drains. Only the drain covering its final read releases it.
            gen.reads.append(inst)
            gen.release = _Proof()
            pending[key] = gen
        elif overlap and op == "v.load":
            gen.reads.append(inst)
            gen.release = _Proof()
            pending_vector[key] = gen
        elif overlap and op == "v.store":
            gen.writes.append(inst)
            pending_vector[key] = gen
        elif op == "v.load":
            gen.vector_reads.append(inst)
        elif op == "v.store":
            gen.vector_writes.append(inst)
            vector = gen
    return [generation.report() for generation in generations]
