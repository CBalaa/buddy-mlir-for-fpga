# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Instruction interpreter for the BDLv1-mini tile program.

The input is the JSON projection of a verified bdl.program. Engine queues
normally retire as late as their completion is observed. An optional finite
queue limit forces early FIFO retirement to stress backpressure. Neither
policy estimates cycle counts or assumes a silicon queue depth.
"""

from collections import Counter, deque

import numpy as np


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
    start = None
    for pos, issue in enumerate(program):
        if issue["op"] == "repeat.begin":
            require(
                start is None and issue["count"] > 0, "invalid panel repeat"
            )
            start, count = pos + 1, issue["count"]
        elif issue["op"] == "repeat.end":
            require(start is not None and start < pos, "unmatched repeat.end")
            for iteration in range(count):
                for entry in program[start:pos]:
                    yield entry, 2 * iteration
            start = None
        elif start is None:
            yield issue, 0
    require(start is None, "missing repeat.end")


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
        if not m or not n:
            # There are no DMA descriptors or input transfers for this ABI.
            a = b = np.empty((0, 0), dtype=np.int8)
        self.ddr = [
            pack(a, tm, tk),
            pack(b if plan["nk"] else b.T, tn, tk),
            pack(c if plan["init"] else np.zeros_like(c), tm, tn),
        ]
        self.ddr.append(np.full_like(self.ddr[2], 0x5A5A5A5A))
        self.written = set()
        self.spm = np.full(4 * 65536, 0xA5, dtype=np.uint8)
        self.initialized = np.zeros_like(self.spm, dtype=bool)
        self.events = {}
        self.arrivals = Counter()
        # A full FIFO can force a transfer to retire early. Even then the
        # issuer must observe its event before it can reuse the descriptor
        # or hand the memory to another engine.
        self.pending_dma = {}
        self.pending_matrix = []
        self.handshake = None
        self.dma = deque()
        self.rvm = deque()
        self.vector = deque()
        self.configured = False
        self.matrices = {}
        self.acc = {}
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
        require(desc not in self.pending_dma, "DMA descriptor reused in flight")
        require(eid == (0, 0, 1, 3)[desc], "wrong DMA event")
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
        require(tile.nbytes % 16 == 0, "short DMA transaction")
        for other in self.pending_matrix:
            require(
                self.disjoint(span, other),
                "DMA conflicts with a pending matrix read or write",
            )
        for other in self.vector:
            require(self.disjoint(span, other), "DMA before RVV completion")
        for _, other in self.pending_dma.values():
            require(self.disjoint(span, other), "overlapping DMA in flight")
        self.pending_dma[desc] = (eid, span)
        self.submit(self.dma, (insn, coord, tile, span), self.complete_dma)

    def complete_dma(self, entry):
        insn, coord, tile, (begin, end) = entry
        data = tile.view(np.uint8).reshape(-1)
        if insn["op"] == "dma.load":
            self.spm[begin:end] = data
            self.initialized[begin:end] = True
        else:
            require(
                self.initialized[begin:end].all(), "DMA reading unwritten SPM"
            )
            require(coord not in self.written, "duplicate DDR writeback")
            self.written.add(coord)
            data[:] = self.spm[begin:end]
        self.counts["dma_bytes"] += end - begin
        self.arrive(insn["id"])

    def matrix(self, insn):
        require(self.configured, "matrix issue before rvm.config")
        span = None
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
            require(
                not self.vector, "matrix issue while RVV stores are pending"
            )
            self.pending_matrix.append(span)
        self.submit(self.rvm, (insn, span), self.complete_matrix)

    def complete_matrix(self, entry):
        insn, span = entry
        op, reg = insn["op"], insn["reg"]
        if op == "rvm.mma":
            lhs, rhs = insn["lhs"], insn["rhs"]
            require(
                reg in self.acc
                and lhs in self.matrices
                and rhs in self.matrices,
                "MMA reads an uninitialized register",
            )
            role_a, a = self.matrices[lhs]
            role_b, b = self.matrices[rhs]
            require(role_a == "A" and role_b == "B", "wrong A/B load role")
            # One hardware operation only. Inputs are 16x32 signed tiles.
            # Addition in the int32 array implements SAT=0 modular arithmetic.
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
        elif op == "rvm.load":
            require(valid.all(), "matrix load from unwritten SPM")
            if narrow:
                require(0 <= reg < 8, "invalid M register")
                self.matrices[reg] = (role, tile.astype(np.int32))
            else:
                require(role == "C" and 8 <= reg < 16, "invalid Acc load")
                self.acc[reg] = tile.copy()
        else:
            raise ValueError(f"unsupported matrix instruction {op}")

    def complete_vector(self, span):
        start, end = span
        require(self.initialized[start:end].all(), "RVV reading unwritten SPM")
        data = self.spm[start:end].view(np.int32)
        for pos in range(0, len(data), 8):
            v8 = data[pos : pos + 8]
            np.maximum(v8, 0, out=v8)
            self.counts["rvv_vectors"] += 1

    def event(self, op, eid, count):
        require(0 <= eid < 64, "invalid event number")
        state = self.events.get(eid)
        if op == "event.bind":
            require(state is None, "event rebound before unbind")
            self.events[eid] = "bound"
        elif op == "event.wait":
            require(state == "bound" and 0 < count <= 65535, "invalid wait")
            # m.wfe drains preceding matrix issues. Its completion may only
            # depend on producers that the single E6 issuer already submitted.
            self.drain(self.rvm, self.complete_matrix)
            while self.arrivals[eid] < count:
                require(self.dma, "deadlock waiting for an unissued producer")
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
            self.events[eid] = "acknowledged"
            self.handshake = ("event.unbind", eid)
            self.pending_dma = {
                desc: entry
                for desc, entry in self.pending_dma.items()
                if entry[0] != eid
            }
            # Only the opt-in merged schedule uses the input wait as
            # proof that previous RVM readers have finished with a slot.
            if eid == 2 or (eid == 0 and self.plan["mode"] == "merge-ab-drain"):
                self.pending_matrix.clear()
        elif op == "event.unbind":
            require(
                state == "acknowledged", "unbind without scalar acknowledgement"
            )
            del self.events[eid]
            self.handshake = None
        else:
            raise ValueError(f"unknown event operation {op}")

    def issue(self, insn, m, n, offset):
        op = insn["op"]
        if self.handshake is not None:
            require(
                self.handshake == (op, insn["id"]),
                f"interrupted event handshake, expected {self.handshake}",
            )
        if op.startswith("event."):
            count = insn["count"] - int(insn["first"] and m != 0)
            self.event(op, insn["id"], count)
        elif op in ("dma.load", "dma.store"):
            require(
                insn["first"]
                == (insn["role"] == "B" and self.plan["resident"]),
                "conditional DMA requires resident B",
            )
            if not insn["first"] or m == 0:
                self.launch(insn, m, n, offset + insn["panel"])
        elif op == "rvm.config":
            require(not self.configured and not self.rvm, "RVM reconfiguration")
            self.matrices.clear()
            self.acc.clear()
            self.configured = True
        elif op == "rvm.arrive":
            require(insn["id"] == 2, "wrong RVM drain event")
            self.drain(self.rvm, self.complete_matrix)
            self.arrive(insn["id"])
            self.handshake = ("event.wait", insn["id"])
        elif op in ("rvm.load", "rvm.store", "rvm.mma"):
            self.matrix(insn)
        elif op == "rvv.relu":
            span = self.span(insn, insn["count"] * 4)
            require(
                not self.rvm
                and not self.pending_dma
                and not self.pending_matrix,
                "RVV before producer completion",
            )
            require(
                self.plan["relu"]
                and not self.activated
                and insn["count"] == self.plan["tm"] * self.plan["tn"],
                "unexpected or incomplete RVV ReLU",
            )
            self.submit(self.vector, span, self.complete_vector)
            self.activated = True
        elif op == "rvv.fence":
            require(self.vector, "fence without an RVV producer")
            self.drain(self.vector, self.complete_vector)
            self.counts["sync"] += 1
        else:
            raise ValueError(f"unknown issue {op}")

    def run(self):
        mp, npan, tm, tn = self.ddr[3].shape
        require(
            mp and npan or not self.plan["program"],
            "issues for an empty output",
        )
        for n in range(npan if mp else 0):
            for m in range(mp):
                self.configured = False
                self.activated = False
                for insn, offset in expand(self.plan["program"]):
                    self.issue(insn, m, n, offset)
                require(
                    not (
                        self.events
                        or self.pending_dma
                        or self.pending_matrix
                        or self.dma
                        or self.rvm
                        or self.vector
                    ),
                    "tile returned with work in flight",
                )
                require(self.activated == self.plan["relu"], "missing RVV ReLU")
                require((m, n) in self.written, "missing final DMA completion")
        for key in ("mma", "sync", "dma_bytes"):
            require(
                self.counts[key] == self.plan["stats"][key],
                f"dynamic {key} differs from plan",
            )
        matrix = self.ddr[3].transpose(0, 2, 1, 3).reshape(mp * tm, npan * tn)
        return matrix[: self.plan["m"], : self.plan["n"]].copy(), dict(
            self.counts
        )
