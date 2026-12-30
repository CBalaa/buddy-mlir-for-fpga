# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Instruction interpreter for the BDLv1-mini tile program.

The input is the JSON projection of a verified bdl.program. Engine queues
normally retire as late as their completion is observed. An optional finite
queue limit forces early FIFO retirement to stress backpressure. Neither
policy estimates cycle counts or assumes a silicon queue depth.
"""

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np
from bdl_stream import Program, sections


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pack(array, height, width):
    """Snapshot matrix into a dense grid of zero-padded DDR blocks."""
    rows, cols = array.shape
    x = (rows + height - 1) // height
    y = (cols + width - 1) // width
    padded = np.zeros((x * height, y * width), dtype=array.dtype)
    padded[:rows, :cols] = array
    return padded.reshape(x, height, y, width).transpose(0, 2, 1, 3).copy()


def expand(program):
    """Expand a legacy K loop, preserving static instruction identity."""
    for part in sections(program):
        require(part.delta is None, "use dynamic_issues for a tile program")
        for pair in range(part.repeat or 1):
            for pc in range(part.begin, part.end):
                yield program[pc], pair * 2


@dataclass
class Generation:
    """One SPM reservation, from producer dispatch to last read retirement."""

    role: str
    coord: tuple
    readers: int
    writers: int = 1
    state: str = "Producing"

    def publish(self):
        require(self.state == "Producing", "SPM generation already published")
        self.writers -= 1
        if self.writers == 0:
            self.state = "Full"

    def acquire(self):
        require(
            self.state in ("Full", "Consuming"), "SPM generation unavailable"
        )
        self.state = "Consuming"

    def release(self):
        require(self.state == "Consuming", "invalid SPM reader return")
        self.readers -= 1
        if self.readers == 0:
            self.state = "Empty"


class Machine:
    """Packed DDR descriptors, SPM byte image, register files and event state."""

    def __init__(self, plan, a, b, c, queue_limit=0):
        m, n, k, tm, tn, tk = (
            plan[key] for key in ("m", "n", "k", "tm", "tn", "tk")
        )
        require(a.shape == (m, k) and a.dtype == np.int8, "bad A input")
        require(
            b.shape == ((n, k) if plan["nk"] else (k, n))
            and b.dtype == np.int8,
            "bad B input",
        )
        require(c.shape == (m, n) and c.dtype == np.int32, "bad C input")
        require(queue_limit >= 0, "queue limit must be nonnegative")
        self.plan = plan
        self.event_consumer = plan.get("event_consumer", "rvm")
        require(self.event_consumer in ("rvm", "rvv"), "unknown event consumer")
        if self.event_consumer == "rvv":
            require(
                plan.get("pipeline") in ("inter", "both")
                and plan["mode"] == "double-buffer"
                and not plan["relu"],
                "RVV event consumer requires cross-tile double-buffer without ReLU",
            )
        self.defer_drain = plan.get("defer_drain", False)
        if self.defer_drain:
            require(
                self.event_consumer == "rvv" and 0 < k <= tk,
                "deferred drain requires single-panel RVV event consumption",
            )
        if not m or not n:
            # There are no DMA descriptors or input transfers for this ABI.
            a = b = np.empty((0, 0), dtype=np.int8)
        self.stream = Program(plan)
        self.ddr = [
            pack(a, tm, tk),
            pack(b if plan["nk"] else b.T, tn, tk),
        ]
        if self.stream.direct_cd:
            # The descriptor addresses row-major DDR. Indexing a tile gives
            # a strided view, including for the destination of a DMA store.
            for tensor in (
                np.ascontiguousarray(c),
                np.full((m, n), 0x5A5A5A5A, np.int32),
            ):
                view = tensor.reshape(m // tm, tm, n // tn, tn)
                self.ddr.append(view.transpose(0, 2, 1, 3))
        else:
            self.ddr.append(
                pack(c if plan["init"] else np.zeros_like(c), tm, tn)
            )
            self.ddr.append(np.full_like(self.ddr[2], 0x5A5A5A5A))
        self.written = set()
        self.spm = np.full(4 * 65536, 0xA5, dtype=np.uint8)
        self.initialized = np.zeros_like(self.spm, dtype=bool)
        self.events = {}
        self.event_tiles = {}
        self.arrivals = Counter()
        # A full FIFO can force a transfer to retire early. Even then the
        # issuer must observe its event before it can reuse the descriptor
        # or hand the memory to another engine.
        self.pending_dma = {}
        self.pending_matrix = []
        self.returned_matrix = 0
        self.matrix_prefixes = {}
        self.pending_markers = set()
        self.pending_vector = set()
        self.drain_point = None
        # Pending accesses and live generations are distinct. An idle slot
        # may still hold the wrong panel of a different output tile.
        self.slots = {}
        self.outputs = {}
        self.products = {}
        self.activated = set()
        self.handshake = None
        self.dma = deque()
        self.rvm = deque()
        self.vector = deque()
        self.configured = False
        self.matrices = {}
        self.acc = {}
        self.acc_tiles = {}
        self.operand_tiles = {}
        self.queue_limit = queue_limit
        self.counts = Counter(dma_bytes=0, mma=0, sync=0)
        self.base = 0x10000000

    def span(self, issue, size, page=False):
        start = issue["addr"] - self.base
        end = start + size
        require(
            start % 32 == 0 and 0 <= start < end <= self.spm.size,
            "misaligned or out of range SPM access",
        )
        if page:
            require(
                start // 4096 == (end - 1) // 4096,
                "matrix access crosses a page",
            )
        require(
            start // 65536 == (end - 1) // 65536, "SPM block crosses a bank"
        )
        return start, end

    def submit(self, queue, entry, retire):
        if self.queue_limit and len(queue) >= self.queue_limit:
            self.counts["backpressure"] += 1
            retire(queue.popleft())
        queue.append(entry)

    def drain(self, queue, retire):
        while queue:
            retire(queue.popleft())

    @staticmethod
    def disjoint(span, other):
        return span[1] <= other[0] or other[1] <= span[0]

    def reserve(self, span, role, coord, writers=1):
        for other, generation in self.slots.items():
            if not self.disjoint(span, other):
                require(
                    generation.state == "Empty",
                    "SPM overwrite before last reader return",
                )
        self.slots[span] = Generation(
            role, coord, self.stream.readers(role, coord[0], coord[1]), writers
        )

    def arrive(self, eid):
        require(
            self.events.get(eid) == "bound", "arrival without a live binding"
        )
        self.arrivals[eid] += 1

    def launch(self, insn, m, n, panel):
        desc = insn["desc"]
        eid = insn["id"]
        require(
            0 <= desc < 4 and insn["role"] == "ABCD"[desc],
            "invalid DMA descriptor",
        )
        require(self.events.get(eid) == "bound", "DMA without a bound event")
        key = desc, panel
        for (operand, part), (owner, _) in self.pending_dma.items():
            if operand == desc:
                require(
                    self.stream.overlap
                    and desc < 2
                    and owner == eid
                    and part != panel,
                    "DMA descriptor reused in flight",
                )
        slot = self.stream.panel_slot(insn["role"], panel, m, n)
        group = slot if desc == 0 else panel
        require(eid == self.stream.dma_event(desc, group), "wrong DMA event")
        if self.stream.independent or self.stream.overlap:
            require(self.event_tiles[eid] == (m, n), "wrong DMA event tile")
        if self.stream.needs_drain(desc):
            require(self.drain_point is None, "DMA before E2 acknowledgement")
        require(
            (desc == 3) == (insn["op"] == "dma.store"), "wrong DMA direction"
        )
        coord = ((m, panel), (n, panel), (m, n), (m, n))[desc]
        require(
            all(0 <= i < dim for i, dim in zip(coord, self.ddr[desc].shape)),
            "DMA outside descriptor",
        )
        tile = self.ddr[desc][coord]
        span = self.span(insn, tile.nbytes)
        if self.stream.overlap:
            require(
                insn["addr"] == self.stream.slots.get((insn["role"], slot)),
                "DMA uses wrong panel slot",
            )
        require(tile.nbytes % 16 == 0, "short DMA transaction")
        for other in self.pending_matrix:
            require(
                self.disjoint(span, other),
                "DMA conflicts with a pending matrix read or write",
            )
        for other in self.pending_vector:
            require(self.disjoint(span, other), "DMA before RVV completion")
        for _, other in self.pending_dma.values():
            require(self.disjoint(span, other), "overlapping DMA in flight")
        if desc == 3:
            self.check_output(coord, span)
            require(
                (coord in self.activated) == self.plan["relu"],
                "missing RVV ReLU",
            )
            self.activated.discard(coord)
            del self.outputs[coord]
            self.slots[span].acquire()
        else:
            self.reserve(span, insn["role"], coord)
        self.pending_dma[key] = (eid, span)
        self.submit(self.dma, (insn, coord, tile, span), self.complete_dma)

    def complete_dma(self, entry):
        insn, coord, tile, (begin, end) = entry
        # SPM is always dense. Flattening a strided DDR destination would
        # silently write back to a temporary copy instead of the tensor.
        data = tile.view(np.uint8)
        local = self.spm[begin:end].reshape(data.shape)
        if insn["op"] == "dma.load":
            local[:] = data
            self.initialized[begin:end] = True
            self.slots[begin, end].publish()
        else:
            require(
                self.initialized[begin:end].all(), "DMA reading unwritten SPM"
            )
            require(coord not in self.written, "duplicate DDR writeback")
            self.written.add(coord)
            data[:] = local
            self.slots[begin, end].release()
        self.counts["dma_bytes"] += end - begin
        self.arrive(insn["id"])

    def check_output(self, coord, span):
        begin, regs = self.outputs.get(coord, (None, ()))
        require(
            begin == span[0] and len(regs) * 1024 == span[1] - span[0],
            "output contains unwritten SPM or a stale generation",
        )

    def matrix(self, insn, m, n):
        require(self.configured, "matrix issue before rvm.config")
        tile = self.stream.ordinal(m, n)
        if self.stream.independent or self.stream.overlap:
            self.stream.check_registers(
                self.acc_tiles, self.operand_tiles, insn, tile
            )
        span = None
        generation = None
        if insn["op"] in ("rvm.load", "rvm.store"):
            width = 32 if insn["role"] in ("A", "B") else 64
            stride = insn["stride"]
            require(stride >= width and not stride % 32, "bad matrix stride")
            span = self.span(insn, 15 * stride + width, page=True)
            for _, other in self.pending_dma.values():
                require(
                    self.disjoint(span, other),
                    "matrix access before DMA completion",
                )
            for other in self.pending_vector:
                require(
                    self.disjoint(span, other),
                    "matrix issue while RVV stores are pending",
                )
            if insn["op"] == "rvm.store":
                reg = insn["reg"]
                base_reg = self.stream.acc_base(tile)
                require(
                    insn["role"] == "D"
                    and base_reg <= reg < base_reg + self.stream.acc_count
                    and stride == 4 * self.plan["tn"],
                    "bad Acc store",
                )
                row, col = divmod(reg - base_reg, self.plan["tn"] // 16)
                base = span[0] - 64 * (row * self.plan["tn"] + col)
                block = (base, base + self.stream.cd_bytes)
                outputs = self.products if self.stream.overlap else self.outputs
                if (m, n) not in outputs:
                    # Publish the complete matrix tile. In the overlap
                    # path this is the product consumed by RVV.
                    self.reserve(
                        block,
                        "P" if self.stream.overlap else "D",
                        (m, n),
                        self.stream.acc_count + self.plan["relu"],
                    )
                    outputs[m, n] = (base, set())
                start, regs = outputs[m, n]
                require(
                    start == base and reg not in regs,
                    "incorrect output microtile",
                )
                regs.add(reg)
                generation = self.slots[block]
            else:
                role = insn["role"]
                panel = self.panel
                if self.stream.overlap:
                    physical = self.stream.panel_at(insn)
                    panel = self.stream.panel_slot(role, physical, m, n)
                expected = {
                    "A": (m, panel),
                    "B": (n, panel),
                    "C": (m, n),
                }.get(role)
                generation = next(
                    (
                        value
                        for (lo, hi), value in self.slots.items()
                        if lo <= span[0]
                        and span[1] <= hi
                        and value.role == role
                        and value.coord == expected
                        and value.state != "Empty"
                    ),
                    None,
                )
                require(
                    generation is not None,
                    "wrong A/B/C load role or unwritten SPM generation",
                )
                generation.acquire()
            self.pending_matrix.append(span)
        self.submit(self.rvm, (insn, span, generation), self.complete_matrix)

    def complete_matrix(self, entry):
        insn, span, generation = entry
        op, reg = insn["op"], insn["reg"]
        if op == "rvm.arrive":
            self.pending_markers.remove(insn["id"])
            self.arrive(insn["id"])
            return
        if op in ("rvm.mma", "rvm.mul"):
            lhs, rhs = insn["lhs"], insn["rhs"]
            require(
                (op == "rvm.mul" or reg in self.acc)
                and lhs in self.matrices
                and rhs in self.matrices,
                "MMA reads an uninitialized register",
            )
            role_a, a = self.matrices[lhs]
            role_b, b = self.matrices[rhs]
            require(role_a == "A" and role_b == "B", "wrong A/B load role")
            # One hardware operation only. Inputs are 16x32 signed tiles.
            # Addition in the int32 array implements SAT=0 modular arithmetic.
            if op == "rvm.mul":
                self.acc[reg] = a @ b.T
            else:
                self.acc[reg] += a @ b.T
            self.counts["mma"] += 1
            return

        start, _ = span
        role = insn["role"]
        stride = insn["stride"]
        narrow = role in ("A", "B")
        width = 32 if narrow else 64
        valid = np.ndarray(
            (16, width), np.bool_, self.initialized, start, (stride, 1)
        )
        tile = np.ndarray(
            (16, 32 if narrow else 16),
            np.int8 if narrow else np.int32,
            self.spm,
            start,
            (stride, 1 if narrow else 4),
        )
        if op == "rvm.store":
            require(role == "D" and reg in self.acc, "bad Acc store")
            tile[:] = self.acc[reg]
            valid[:] = True
            generation.publish()
        elif op == "rvm.load":
            require(valid.all(), "matrix load from unwritten SPM")
            if narrow:
                require(0 <= reg < 8, "invalid M register")
                self.matrices[reg] = (role, tile.astype(np.int32))
            else:
                require(role == "C" and 8 <= reg < 16, "invalid Acc load")
                self.acc[reg] = tile.copy()
            generation.release()
        else:
            raise ValueError(f"unsupported matrix instruction {op}")

    def add_rows(self, insn, m, n):
        """Read four product and C rows, retaining D ownership through E7."""
        require(self.stream.overlap and insn["count"] == 256, "bad RVV add")
        coord = (m, n)
        size = self.stream.cd_bytes
        length = insn["count"] * 4
        offset = insn["addr"] - self.stream.slots["D", 0]
        require(
            0 <= offset < size and offset % length == 0,
            "invalid RVV row offset",
        )
        spans = []
        for role, key in (("P", "lhs"), ("C", "rhs"), ("D", "addr")):
            addr = self.stream.slots[role, 0]
            require(insn[key] == addr + offset, "wrong RVV row address")
            block = self.span({"addr": addr}, size)
            require(
                all(self.disjoint(block, s) for s in self.pending_matrix)
                and all(
                    self.disjoint(block, s)
                    for _, s in self.pending_dma.values()
                ),
                "RVV before producer completion",
            )
            if role == "D":
                if coord not in self.outputs:
                    self.reserve(block, role, coord, size // length)
                    self.outputs[coord] = block[0], set()
                _, rows = self.outputs[coord]
                require(offset not in rows, "duplicate RVV row group")
                rows.add(offset)
            generation = self.slots.get(block)
            require(
                generation
                and generation.role == role
                and generation.coord == coord,
                "wrong RVV buffer generation",
            )
            if role != "D":
                generation.acquire()
            self.pending_vector.add(block)
            spans.append((block[0] + offset, generation))
        if len(self.outputs[coord][1]) == size // length:
            del self.products[coord]
        self.submit(self.vector, spans, self.complete_add)

    def complete_add(self, spans):
        (lhs, product), (rhs, seed), (dst, output) = spans
        for src in (lhs, rhs):
            require(
                self.initialized[src : src + 1024].all(),
                "RVV reading unwritten SPM",
            )
        # Non-saturating vector addition preserves the low 32 bits.
        data = self.spm.view(np.uint32)
        np.add(
            data[lhs // 4 : lhs // 4 + 256],
            data[rhs // 4 : rhs // 4 + 256],
            out=data[dst // 4 : dst // 4 + 256],
        )
        self.initialized[dst : dst + 1024] = True
        self.counts["rvv_vectors"] += 4
        product.release()
        seed.release()
        output.publish()

    def complete_vector(self, span):
        start, end = span
        require(self.initialized[start:end].all(), "RVV reading unwritten SPM")
        data = self.spm[start:end].view(np.int32)
        for pos in range(0, len(data), 8):
            v8 = data[pos : pos + 8]
            np.maximum(v8, 0, out=v8)
            self.counts["rvv_vectors"] += 1
        self.slots[span].publish()

    def event(self, op, eid, count, tile):
        require(0 <= eid < 64, "invalid event number")
        state = self.events.get(eid)
        if (
            self.stream.independent or self.stream.overlap
        ) and state is not None:
            require(self.event_tiles[eid] == tile, "wrong event tile")
        if op == "event.bind":
            require(state is None, "event rebound before unbind")
            self.events[eid] = "bound"
            self.event_tiles[eid] = tile
        elif op == "event.wait":
            require(state == "bound" and 0 < count <= 65535, "invalid wait")
            # Only m.wfe drains preceding matrix issues. v.wfe waits on
            # arrivals independently of the RVM queue. A matrix producer
            # can retire through its own marker without draining later work.
            if self.event_consumer == "rvm":
                self.drain(self.rvm, self.complete_matrix)
            if self.stream.join_c_product and eid == 3:
                require(
                    count == 2
                    and eid in self.matrix_prefixes
                    and self.pending_dma.get((2, 0), (None,))[0] == eid,
                    "E3 requires both C DMA and product arrival",
                )
            while self.arrivals[eid] < count:
                # The RVM marker can finish before DMA. Keep its prefix
                # for ack, but never drain later work to await the DMA.
                if eid in self.pending_markers:
                    require(self.rvm, "deadlock waiting for matrix prefix")
                    self.complete_matrix(self.rvm.popleft())
                else:
                    require(
                        self.dma, "deadlock waiting for an unissued producer"
                    )
                    self.complete_dma(self.dma.popleft())
            require(
                self.arrivals[eid] == count
                and all(i["id"] != eid for i, *_ in self.dma),
                "wrong event count",
            )
            self.events[eid] = "waited"
            self.handshake = ("event.clear", eid)
            self.counts["sync"] += 1
        elif op == "event.clear":
            require(state == "waited", "clear without completed wait")
            self.arrivals[eid] = 0
            self.events[eid] = "cleared"
            self.handshake = ("event.ack", eid)
        elif op == "event.ack":
            require(state == "cleared", "scalar acknowledgement before clear")
            if self.event_consumer == "rvv":
                # v.inquire writes a scalar register. Its dependent shift
                # and unbind establish observation of the preceding clear.
                self.counts["rvv_inquires"] += 1
            if eid == 0 and not self.stream.overlap:
                self.panel += 1
            self.events[eid] = "acknowledged"
            self.handshake = ("event.unbind", eid)
            self.pending_dma = {
                key: entry
                for key, entry in self.pending_dma.items()
                if entry[0] != eid
            }
            if self.stream.overlap:
                if eid in self.matrix_prefixes:
                    # Only earlier accesses belong to this m.arrive. Later
                    # readers of a resident slot keep that generation live.
                    limit = self.matrix_prefixes.pop(eid)
                    if limit > self.returned_matrix:
                        del self.pending_matrix[: limit - self.returned_matrix]
                        self.returned_matrix = limit
                elif eid == 7:
                    self.pending_vector.clear()
            elif eid == 2:
                require(self.drain_point is not None, "missing RVM drain")
                owner, prefix = self.drain_point
                require(owner == tile, "wrong RVM drain tile")
                del self.pending_matrix[:prefix]
                self.drain_point = None
            elif eid == 0 and self.plan["mode"] == "merge-ab-drain":
                # Only the merged RVM input wait also releases readers.
                self.pending_matrix.clear()
        elif op == "event.unbind":
            require(
                state == "acknowledged", "unbind without scalar acknowledgement"
            )
            del self.events[eid]
            del self.event_tiles[eid]
            self.handshake = None
        else:
            raise ValueError(f"unknown event operation {op}")

    def issue(self, insn, m, n):
        op = insn["op"]
        if self.handshake is not None:
            require(
                self.handshake == (op, insn["id"]),
                f"interrupted event handshake, expected {self.handshake}",
            )
        if op.startswith("event."):
            self.event(op, insn["id"], insn["count"], (m, n))
        elif op in ("dma.load", "dma.store"):
            self.launch(insn, m, n, insn["panel"])
        elif op == "rvm.config":
            require(not self.configured and not self.rvm, "RVM reconfiguration")
            self.matrices.clear()
            self.acc.clear()
            self.configured = True
        elif op == "rvm.arrive" and self.stream.overlap:
            eid = insn["id"]
            require(
                eid in (3, 4)
                and eid not in self.matrix_prefixes
                and self.event_tiles.get(eid) == (m, n),
                "invalid RVM prefix arrival",
            )
            self.matrix_prefixes[eid] = self.returned_matrix + len(
                self.pending_matrix
            )
            self.pending_markers.add(eid)
            self.submit(self.rvm, (insn, None, None), self.complete_matrix)
        elif op == "rvm.arrive":
            require(insn["id"] == 2, "wrong RVM drain event")
            require(self.drain_point is None, "duplicate RVM drain")
            if self.stream.independent:
                require(
                    self.event_tiles.get(2) == (m, n), "wrong RVM drain tile"
                )
            self.drain(self.rvm, self.complete_matrix)
            # This E2 only covers operations through this arrival. A
            # single-panel RVV program may issue the next tile's reads
            # before it acknowledges the preceding tile's drain.
            self.drain_point = ((m, n), len(self.pending_matrix))
            self.arrive(insn["id"])
            if not self.defer_drain:
                self.handshake = ("event.wait", insn["id"])
        elif op in ("rvm.load", "rvm.store", "rvm.mma") or (
            op == "rvm.mul" and self.stream.overlap
        ):
            self.matrix(insn, m, n)
        elif op == "rvv.add":
            self.add_rows(insn, m, n)
        elif op == "rvv.arrive":
            require(
                self.stream.overlap
                and insn["id"] == 7
                and self.event_tiles.get(7) == (m, n)
                and self.pending_vector
                and (m, n) in self.outputs
                and (m, n) not in self.products,
                "invalid RVV prefix arrival",
            )
            self.drain(self.vector, self.complete_add)
            self.counts["rvv_master_queries"] += 1
            self.arrive(7)
            self.handshake = ("event.wait", 7)
        elif op == "rvv.relu":
            span = self.span(insn, insn["count"] * 4)
            require(
                all(self.disjoint(span, other) for other in self.pending_matrix)
                and all(
                    self.disjoint(span, other)
                    for _, other in self.pending_dma.values()
                ),
                "RVV before producer completion",
            )
            require(
                self.plan["relu"]
                and (m, n) not in self.activated
                and insn["count"] == self.plan["tm"] * self.plan["tn"],
                "unexpected or incomplete RVV ReLU",
            )
            self.check_output((m, n), span)
            self.submit(self.vector, span, self.complete_vector)
            self.pending_vector.add(span)
            self.activated.add((m, n))
        elif op == "rvv.fence":
            require(self.vector, "fence without an RVV producer")
            self.drain(self.vector, self.complete_vector)
            self.pending_vector.clear()
            self.counts["sync"] += 1
        else:
            raise ValueError(f"unknown issue {op}")

    def run(self):
        mp, npan, tm, tn = self.ddr[3].shape
        require(
            mp and npan or not self.plan["program"],
            "issues for an empty output",
        )
        stream = self.stream
        for tile in range(stream.total):
            self.panel = -1
            if not stream.cross:
                self.configured = False
            for _, m, n, insn in stream.iteration(tile):
                self.issue(insn, m, n)
            # Only explicitly scheduled cross-tile work can survive a
            # backedge. All queues, consumers and descriptors must retire
            # before returning to the caller, even after early FIFO drains.
            if not stream.cross or tile + 1 == stream.total:
                require(
                    not (
                        self.events
                        or self.pending_dma
                        or self.pending_matrix
                        or self.pending_vector
                        or self.matrix_prefixes
                        or self.products
                        or self.dma
                        or self.rvm
                        or self.vector
                        or self.acc_tiles
                    ),
                    "tile returned with work in flight",
                )
                require(
                    not self.outputs and len(self.written) == tile + 1,
                    "missing final DMA completion",
                )
        require(
            all(slot.state == "Empty" for slot in self.slots.values()),
            "unreturned SPM generation at kernel exit",
        )
        for key in ("mma", "sync", "dma_bytes"):
            require(
                self.counts[key] == self.plan["stats"][key],
                f"dynamic {key} differs from plan",
            )
        matrix = self.ddr[3].transpose(0, 2, 1, 3).reshape(mp * tm, npan * tn)
        return matrix[: self.plan["m"], : self.plan["n"]].copy(), dict(
            self.counts
        )
