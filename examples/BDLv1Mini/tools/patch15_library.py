# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Decode the Patch15 library's 256^3 INT8 timed call for physical replay.

Only candidate.dump and candidate.bin are read. Include JAL through RET between
the two mcycle reads, excluding warm-up and both reads. Model a successful
call (no error status bits), following the actual traversal table and branch
instructions. This checks issue order and traffic, not numerical correctness.
"""

import re
from collections import Counter
from zipfile import ZipFile

from device_trace import MASK, REGISTERS, _parse, _signed, verify_rvv_ack


def _image(archive):
    with ZipFile(archive) as package:
        prefix = "int8-int32/256/candidate."
        dump = package.read(prefix + "dump").decode()
        binary = package.read(prefix + "bin")
    labels = {
        name: int(addr, 16)
        for addr, name in re.findall(r"^([0-9a-f]+) <(\w+)>:", dump, re.M)
    }
    symbols = {
        "_start",
        "timed_call",
        "timed_resume",
        "gemm_ordinary",
        "kernel_ret",
    }
    if not symbols <= labels.keys():
        raise ValueError("missing library symbols")
    base = labels["_start"]
    call, resume = labels["timed_call"], labels["timed_resume"]
    begin, end = labels["gemm_ordinary"], labels["kernel_ret"]
    code = _parse(dump)
    # 64 packed tile coordinates are embedded immediately after RET.
    if not base <= call - 4 < call < resume < begin < end < base + len(binary):
        raise ValueError("unexpected library layout")
    for pc in range(call - 4, end + 4 + 64 * 4, 4):
        offset = pc - base
        data = binary[offset : offset + 4]
        if (
            pc not in code
            or code[pc][0] != pc + 4
            or len(data) != 4
            or int.from_bytes(data, "little") != code[pc][1]
        ):
            raise ValueError(f"library dump/BIN mismatch at 0x{pc:x}")
    if resume != call + 4 or any(
        code[pc][1] & ~0xF80 != 0xB0002073 for pc in (call - 4, resume)
    ):
        raise ValueError("missing mcycle boundaries")
    return code, call, begin, end


def _matrix(word, read):
    func, rd = word >> 25, (word >> 7) & 31
    a, b = (word >> 15) & 31, (word >> 20) & 31
    if func == 0x4A:
        return {
            "op": "m.mma",
            "reg": rd,
            "lhs": a,
            "rhs": b,
            "work": 16 * 16 * 32,
        }
    if func in (0x51, 0x6B):
        expected = (
            {0: 16, 1: 32, 2: 16, 4: 0}.get(b)
            if func == 0x6B
            else {1: 0x40000020, 3: 0x40000008}.get(b)
        )
        if read(a) != expected:
            raise ValueError("unsupported library matrix configuration")
        return {"op": "m.config", "field": b}
    if func not in (0x54, 0x56) or rd >= 24:
        raise ValueError("unsupported library matrix instruction")
    store = func == 0x56
    role = "D" if store else "A" if rd < 8 else "B" if rd >= 16 else "C"
    return {
        "op": "m.store" if store else "m.load",
        "role": role,
        "reg": rd & 15,
        "addr": read(a),
        "stride": read(b),
        "rows": 16,
        "bytes": 512 if role in "AB" else 1024,
    }


class _DMA:
    def __init__(self):
        self.pending = None
        self.fields = {}

    def write(self, csr, value):
        if 0x180 <= csr <= 0x1BF and value == 0:
            if self.pending is not None:
                raise ValueError("DMA event overwritten before launch")
            self.pending = csr - 0x180
            return {"op": "dma.event", "event": self.pending}
        if csr != 0xCB:
            if csr not in (3, 4, 5, 6, 7, 8, 9, 10, 16, 0x92):
                raise ValueError(f"unsupported DMA CSR {csr}")
            self.fields[csr] = value
            return {"op": "dma.prepare", "csr": csr}
        role = {0x1004: "A", 0x1014: "B", 0x1024: "C", 0x9035: "D"}.get(value)
        if (
            not role
            or self.pending is None
            or not {3, 6, 8} <= self.fields.keys()
        ):
            raise ValueError("invalid DMA launch")
        event, self.pending = self.pending, None
        rows, cols = divmod(self.fields.pop(3), 65536)
        stride = cols * (1 if role in "AB" else 4)
        if rows != 32 or stride != (256 if role in "AB" else 128):
            raise ValueError("unexpected library DMA box")
        row, col = divmod(self.fields.pop(8), 65536)
        return {
            "op": "dma.store" if role == "D" else "dma.load",
            "role": role,
            "desc": "ABCD".index(role),
            "event": event,
            "addr": self.fields.pop(6),
            "rows": rows,
            "stride": stride,
            "bytes": rows * stride,
            "row": row,
            "col": col,
        }


def _walk(code, call, begin, end):
    regs = [0] + [None] * 31
    pc = call
    dma = _DMA()

    def read(index):
        if regs[index] is None:
            raise ValueError(f"uninitialized {REGISTERS[index]} at 0x{pc:x}")
        return regs[index]

    for step in range(100000):
        if step and (not begin <= pc <= end or pc % 4):
            raise ValueError(f"branch outside library kernel at 0x{pc:x}")
        following, word, mnemonic, _ = code[pc]
        op, rd, func = word & 127, (word >> 7) & 31, (word >> 12) & 7
        a, b = (word >> 15) & 31, (word >> 20) & 31
        imm = word >> 20
        value = None
        src = []
        issue = {"op": "scalar"}
        if op == 0x2B:
            issue = _matrix(word, read)
            if issue["op"] in ("m.load", "m.store"):
                src = [a, b]
            elif issue["op"] == "m.config":
                src = [a]
        elif op == 0x0B:
            src = [a]
            if word == 0x0520028B:  # DMA status, success path
                value = 0
            elif func == 0 and not rd:
                issue = dma.write(imm, read(a))
            elif (
                func == 1 and not rd and not imm % 16 and read(a) in (0, 0x4010)
            ):
                kind = "event.bind" if read(a) else "event.unbind"
                issue = {"op": kind, "event": imm >> 4}
            elif func == 2 and 128 <= imm < 192 and not rd:
                issue = {"op": "v.wfe", "event": imm - 128, "count": read(a)}
            elif func == 2 and 192 <= imm < 256 and not rd and not a:
                issue = {"op": "v.clear", "event": imm - 192}
            elif func == 2 and imm < 64:
                verify_rvv_ack(word, code[pc + 4][1], code[pc + 8][1])
                value = 0x1F  # stripped by the dependent shift
                issue = {"op": "v.inquire", "event": imm}
            elif func == 3 and imm % 4 == 1 and not a and not rd:
                issue = {"op": "m.arrive", "event": imm // 4}
            else:
                raise ValueError(f"unsupported library issue at 0x{pc:x}")
        elif op in (0x17, 0x37):
            value = _signed(word & ~4095, 32) + (pc if op == 0x17 else 0)
        elif op in (0x13, 0x1B) and func in (0, 1, 5, 7):
            src = [a]
            x, y = read(a), _signed(imm, 12)
            value = {0: x + y, 1: x << (y & 63), 5: x >> (y & 63), 7: x & y}[
                func
            ]
            if op == 0x1B:
                value = _signed(value, 32)
        elif op == 0x33 and func in (4, 6, 7):
            src = [a, b]
            x, y = read(a), read(b)
            value = {4: x ^ y, 6: x | y, 7: x & y}[func]
        elif op == 3 and func == 2:
            src = [a]
            addr = read(a) + _signed(imm, 12)
            if addr % 4 or not end < addr <= end + 64 * 4:
                raise ValueError("library load outside traversal table")
            value = _signed(code[addr][1], 32)
        elif op == 0x63 and func in (0, 1, 6):
            src = [a, b]
            x, y = read(a), read(b)
            taken = {0: x == y, 1: x != y, 6: x < y}[func]
            offset = ((word >> 31) << 12) | ((rd & 1) << 11)
            offset |= ((word >> 25) & 63) << 5 | (rd & 30)
            target = pc + _signed(offset, 13)
            issue = {"op": "branch", "taken": taken, "target": target}
            if taken:
                following = target
        elif op == 0x6F:
            value = following
            offset = ((word >> 31) << 20) | (word & 0xFF000)
            offset |= ((imm & 1) << 11) | ((imm >> 1 & 1023) << 1)
            following = pc + _signed(offset, 21)
            issue = {"op": "branch", "taken": True, "target": following}
            if pc == call and (rd != 1 or following != begin):
                raise ValueError("unexpected library call target")
        elif word == 0x8067:
            src = [1]
            issue = {"op": "branch", "taken": True, "target": read(1)}
            if (
                pc != end
                or read(1) != call + 4
                or read(10)
                or dma.pending is not None
            ):
                raise ValueError("invalid library return")
        elif word == 0x0FF0000F:
            issue = {"op": "fence"}
        elif word in (0x3002A073, 0x00205073, 0x80001073, 0x80002873):
            src = [a]
            value = 0  # no matrix errors
        else:
            raise ValueError(f"unsupported instruction at 0x{pc:x}")
        if rd and value is not None:
            regs[rd] = value & MASK
            issue["dst"] = REGISTERS[rd]
        yield dict(
            issue,
            pc=pc,
            word=word,
            mnemonic=mnemonic,
            src=[REGISTERS[i] for i in src if i],
            compressed=False,
        )
        if word == 0x8067:
            return
        pc = following
    raise ValueError("library call exceeded instruction limit")


def _check_events(issues):
    """Count commands assigned to each event generation before its wait."""
    events = {}
    for issue in issues:
        kind = issue["op"]
        eid = issue.get("event")
        state = events.get(eid)
        if kind == "event.bind" and state is None:
            events[eid] = 0
        elif kind in ("m.arrive", "dma.load", "dma.store") and isinstance(
            state, int
        ):
            events[eid] += 1
        elif kind == "v.wfe" and state == issue["count"] and state:
            events[eid] = "wait"
        elif kind == "v.clear" and state == "wait":
            events[eid] = "clear"
        elif kind == "v.inquire" and state == "clear":
            events[eid] = "ack"
        elif kind == "event.unbind" and state == "ack":
            del events[eid]
        elif eid is not None and kind != "dma.event":
            raise ValueError(f"invalid {kind} on E{eid} in state {state}")
        yield issue
    if events:
        raise ValueError("outstanding library events")


def expand(archive):
    """Yield one issue per dynamic instruction in the measured library call."""
    counts = Counter()
    transfers = Counter()
    tiles = {"C": set(), "D": set()}
    for issue in _check_events(_walk(*_image(archive))):
        kind = issue["op"]
        counts[kind] += 1
        if kind in ("dma.load", "dma.store"):
            role = issue["role"]
            transfers[role] += 1
            if role in tiles:
                tiles[role].add((issue["row"], issue["col"]))
        yield issue
    expected = {
        "scalar": 8453,
        "branch": 256,
        "dma.prepare": 593,
        "fence": 1,
        "m.config": 20,
        "m.load": 2304,
        "m.store": 256,
        "m.mma": 2048,
        "m.arrive": 64,
        "v.wfe": 192,
    }
    if any(counts[k] != v for k, v in expected.items()) or transfers != Counter(
        A=24, B=43, C=64, D=64
    ):
        raise ValueError("unexpected 256^3 library instruction counts")
    coordinates = range(0, 256, 32)
    expected_tiles = {(m, n) for m in coordinates for n in coordinates}
    if any(positions != expected_tiles for positions in tiles.values()):
        raise ValueError("incomplete library C/D traversal")
