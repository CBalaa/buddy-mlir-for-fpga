# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Compare the scalar control flow of bdl_program with its BDL issue plan.

GNU objdump decodes RV64 integer instructions (including compressed forms).
Custom instructions are read directly from the instruction words. Only the
scalar subset needed to calculate accelerator operands is interpreted. DMA
data, matrix arithmetic and queue behavior are checked by simulator.py.
"""

import re
from itertools import zip_longest

from bdl_stream import dynamic_issues

REGISTERS = [
    "zero",
    "ra",
    "sp",
    "gp",
    "tp",
    "t0",
    "t1",
    "t2",
    "s0",
    "s1",
    "a0",
    "a1",
    "a2",
    "a3",
    "a4",
    "a5",
    "a6",
    "a7",
    "s2",
    "s3",
    "s4",
    "s5",
    "s6",
    "s7",
    "s8",
    "s9",
    "s10",
    "s11",
    "t3",
    "t4",
    "t5",
    "t6",
]
MASK = (1 << 64) - 1


def verify_rvv_ack(query, shift, unbind):
    """Verify the contiguous v.inquire -> srli 5 -> control dependency."""
    rd = (query >> 7) & 31
    eid = query >> 20
    if not rd or query & 0xFC0FF07F != 0x200B:
        raise ValueError("invalid v.inquire destination, source or event ID")
    # GCC may compress srli when rd is one of x8..x15.
    full = 0x00505013 | (rd << 15) | (rd << 7)
    short = 0x8015 | ((rd - 8) << 7)
    if shift != full and not (8 <= rd < 16 and shift == short):
        raise ValueError("v.inquire must feed srli by 5 in the same register")
    if unbind != (0x100B | (eid << 24) | (rd << 15)):
        raise ValueError("v.inquire must feed the matching Event unbind")
    return rd


def verify_rvv_arrival(query, arrival):
    """v.arrive uses the master selected by the immediately preceding query."""
    if query & 0xFC0FFFFF != 0x200B or arrival != query | (1 << 26):
        raise ValueError("v.arrive requires a matching v.inquire")


def _issue(word, regs):
    """Keep literal instruction fields, resolving only integer registers."""
    opcode = word & 127
    src = (word >> 15) & 31
    if opcode == 0x2B:
        func = word >> 25
        if func in (0x54, 0x56):  # matrix memory address and row stride
            return word & ~0x1FF8000, regs[src], regs[(word >> 20) & 31]
        if func in (0x51, 0x6B):  # type and tile configuration
            return word & ~0xF8000, regs[src]
    if opcode in (0x0B, 7, 0x27):  # DMA, Event, vector memory
        return word & ~0xF8000, regs[src]
    if opcode == 0x57 and (word >> 12) & 7 == 7:  # vsetvli
        dst = (word >> 7) & 31
        wide = word >> 20 == 0xD3  # e32/m8, VL=64
        if not src or (not dst and not wide) or regs[src] is None:
            raise ValueError("invalid vsetvli register")
        avl = regs[src]
        if dst:
            regs[dst] = min(avl, 64 if wide else 8)
        return word & ~0xF8F80, avl
    return (word,)


def _signed(value, width=64):
    sign = 1 << (width - 1)
    return ((value & (2 * sign - 1)) ^ sign) - sign


def _parse(body):
    code = {}
    pattern = r"^[ \t]*([0-9a-f]+):\s+([0-9a-f]{4,8})\s+(\S+)([^\n]*)"
    for addr, bits, op, operands in re.findall(pattern, body, re.M):
        pc, word = int(addr, 16), int(bits, 16)
        fields = operands.split("#")[0].split()
        args = fields[0].split(",") if fields else []
        code[pc] = (pc + len(bits) // 2, word, op, args)
    return code


def _execute(body, *, on_scalar=None):
    """Yield device issues, optionally reporting intervening scalar PCs.

    The observer receives (pc, taken). Only control transfers have a Boolean
    outcome. The normal verification path does not collect a scalar trace.
    """
    code = _parse(body)
    if not code:
        raise ValueError("empty disassembly for bdl_program")
    regs = [None] * 32
    regs[0], regs[2] = 0, 0x4000
    stack = {}
    pc = min(code)
    gap = 0

    def read(name):
        value = regs[REGISTERS.index(name)]
        if value is None:
            raise ValueError(f"uninitialized scalar {name} at 0x{pc:x}")
        return value

    while True:
        if pc not in code:
            raise ValueError(f"branch outside bdl_program to 0x{pc:x}")
        gap += 1
        if gap > len(code) + 1:
            raise ValueError("scalar loop made no progress")
        following, word, op, args = code[pc]
        taken = None
        if word & 0xFC00707F == 0x200B:  # v.inquire
            if following not in code:
                raise ValueError("truncated v.inquire acknowledgement")
            next_pc, shift, _, _ = code[following]
            if word & 0xF80:
                if next_pc not in code:
                    raise ValueError("truncated v.inquire acknowledgement")
                rd = verify_rvv_ack(word, shift, code[next_pc][1])
                # The shift must clear the nonzero masterId/phaseValid result.
                regs[rd] = 0x1F
            else:
                verify_rvv_arrival(word, shift)
            yield pc, (word & ~0xF80,)
            gap = 0
        elif word & 127 in (0x0B, 0x2B, 7, 0x27, 0x57, 0x73, 0x0F):
            yield pc, _issue(word, regs)
            gap = 0
        elif op == "ret":
            if regs[2] != 0x4000:
                raise ValueError("unbalanced stack")
            if on_scalar:
                on_scalar(pc, True)
            return
        elif op == "j":
            taken = True
            following = int(args[0], 16)
        elif op in ("bgeu", "bltu", "bge", "blt"):
            # GCC uses range tests for the two-tile E3 guard and stage
            # rotation. Registers hold unsigned RV64 bit patterns.
            lhs, rhs = read(args[0]), read(args[1])
            if not op.endswith("u"):
                lhs, rhs = _signed(lhs), _signed(rhs)
            taken = (lhs < rhs) == op.startswith("blt")
            if taken:
                following = int(args[-1], 16)
        elif op in ("bne", "beq", "bnez", "beqz"):
            rhs = 0 if op.endswith("z") else read(args[1])
            taken = (read(args[0]) == rhs) == op.startswith("beq")
            if taken:
                following = int(args[-1], 16)
        elif op in ("sd", "ld", "sw", "lw", "lwu"):
            match = re.fullmatch(r"(-?\d+)\(sp\)", args[1])
            if not match:
                raise ValueError("non-stack scalar memory in bdl_program")
            offset = read("sp") + int(match[1])
            width = 8 if op.endswith("d") else 4
            if not read("sp") <= offset <= 0x4000 - width or offset % width:
                raise ValueError("scalar access outside aligned stack frame")
            reg = REGISTERS.index(args[0])
            if op.startswith("s"):
                stack[offset] = width, regs[reg]
            else:
                if offset not in stack or stack[offset][0] != width:
                    raise ValueError("uninitialized scalar stack slot")
                value = stack[offset][1]
                if value is not None and op == "lw":
                    value = _signed(value, 32) & MASK
                if value is not None and op == "lwu":
                    value &= 0xFFFFFFFF
                regs[reg] = value
        elif op != "nop":
            if not args or args[0] not in REGISTERS:
                raise ValueError(f"unsupported scalar instruction {op}")
            rd = REGISTERS.index(args[0])
            if op == "li":
                value = int(args[1], 0)
            elif op == "lui":
                value = _signed(int(args[1], 0) << 12, 32)
            elif op in ("mv", "sext.w", "neg"):
                value = read(args[1]) * (-1 if op == "neg" else 1)
            elif op == "zext.b":
                value = read(args[1]) & 0xFF
            elif op in ("seqz", "snez"):
                value = int((read(args[1]) == 0) == (op == "seqz"))
            elif len(args) == 3:
                lhs = read(args[1])
                rhs = read(args[2]) if args[2] in REGISTERS else int(args[2], 0)
                if op in ("add", "addi", "addw", "addiw"):
                    value = lhs + rhs
                elif op in ("sub", "subw"):
                    value = lhs - rhs
                elif op in ("mul", "mulw"):
                    value = lhs * rhs
                elif op in ("and", "andi"):
                    value = lhs & rhs
                elif op in ("or", "ori"):
                    value = lhs | rhs
                elif op in ("xor", "xori"):
                    value = lhs ^ rhs
                elif op in ("slli", "slliw"):
                    value = lhs << rhs
                elif op == "srli":
                    value = lhs >> rhs
                else:
                    raise ValueError(f"unsupported scalar instruction {op}")
            else:
                raise ValueError(f"unsupported scalar instruction {op}")
            if op.endswith("w"):
                value = _signed(value, 32)
            if rd:
                regs[rd] = value & MASK
        if gap and on_scalar:
            on_scalar(pc, taken)
        pc = following


def _expected(plan, spm_base=0x10000000):
    delta = spm_base - 0x10000000
    rvv_events = plan.get("event_consumer", "rvm") == "rvv"
    tm, tn, tk = plan["tm"], plan["tn"], plan["tk"]
    mt = (plan["m"] + tm - 1) // tm
    nt = (plan["n"] + tn - 1) // tn
    panels = (plan["k"] + tk - 1) // tk
    direct = plan.get("direct_cd", False)
    cd_rows = plan["m"] if direct else mt * tm * nt
    rows = (mt * tm * panels, nt * tn * panels, cd_rows, cd_rows)
    fixed_slice = plan.get("hoist_zero_slice") and max(rows) <= 65536
    if not mt or not nt:
        return
    if fixed_slice:
        yield 0x0090000B, 0

    for _, m, n, insn in dynamic_issues(plan):
        op, eid = insn["op"], insn["id"]
        if op == "rvm.config":
            yield 0xD640002B, 0
            yield 0xD600002B, 16
            yield 0xD620002B, 16
            yield 0xD610002B, 32
            for reg in range(8):
                yield 0xA230002B | (reg << 7), 0x40000008
            for reg in range(8, 16):
                yield 0xA210002B | (reg << 7), 0x40000020
        elif op in ("rvm.load", "rvm.store"):
            rd = insn["reg"] + (16 if insn["role"] == "B" else 0)
            base = 0xA800002B if op == "rvm.load" else 0xAC00002B
            yield base | (rd << 7), insn["addr"] + delta, insn["stride"]
        elif op in ("rvm.mma", "rvm.mul"):
            yield (
                (0x9400002B if op == "rvm.mma" else 0xD800002B)
                | (insn["reg"] << 7)
                | (insn["lhs"] << 15)
                | (insn["rhs"] << 20),
            )
        elif op in ("dma.load", "dma.store"):
            desc = insn["desc"]
            p = insn["panel"]
            x = 0
            if desc == 0:
                row = (m * panels + p) * tm
            elif desc == 1:
                row = (n * panels + p) * tn
            elif direct:
                row, x = m * tm, n * tn
            else:
                row = (m * nt + n) * tm
            z, y = divmod(row, 4096) if rows[desc] > 65536 else (0, row)
            h = tn if desc == 1 else tm
            w = tk if desc < 2 else tn
            yield 0x0060000B, insn["addr"] + delta
            yield 0x0030000B, (h << 16) | w
            yield 0x0080000B, (y << 16) | x
            if not fixed_slice:
                yield 0x0090000B, z
            yield 0x1800000B | (eid << 20), 0
            yield (
                0x0CB0000B,
                0x1004 | (desc << 4) | (0x8001 if desc == 3 else 0),
            )
        elif op in ("event.bind", "event.unbind"):
            mask = 0x4010 if rvv_events else 0x4100
            yield (
                0x100B | (eid << 24),
                mask if op == "event.bind" else 0,
            )
        elif op == "event.wait":
            if rvv_events:
                yield 0x0800200B | (eid << 20), insn["count"]
            else:
                yield 0x0020300B | (eid << 22), insn["count"]
        elif op == "event.clear":
            if rvv_events:
                yield 0x0C00200B | (eid << 20), 0
            else:
                yield 0x0030300B | (eid << 22), 0
        elif op == "event.ack":
            yield (0x200B | (eid << 20),) if rvv_events else (0x81102073,)
        elif op == "rvm.arrive":
            yield 0x0010300B | (eid << 22), 0
        elif op == "rvv.arrive":
            yield (0x200B | (eid << 20),)
            yield 0x0400200B | (eid << 20), 0
        elif op == "rvv.add":
            yield 0x0D307057, 64
            for offset in range(0, insn["count"] * 4, 256):
                yield 0x02006407, insn["lhs"] + delta + offset
                yield 0x02006807, insn["rhs"] + delta + offset
                yield (0x02880457,)
                yield 0x02006427, insn["addr"] + delta + offset
        elif op == "rvv.relu":
            for idx in range(0, insn["count"], 8):
                yield 0x0D007057, insn["count"] - idx
                yield 0x02006407, insn["addr"] + delta + idx * 4
                yield (0x1E804457,)
                yield 0x02006427, insn["addr"] + delta + idx * 4
        elif op == "rvv.fence":
            yield (0x0FF0000F,)
        else:
            raise ValueError(f"unexpected BDL opcode {op}")


def verify_trace(body, plan, *, spm_base=0x10000000):
    """Check the full stream, including loop backedges and resident guards."""
    count = 0
    for count, (expected, emitted) in enumerate(
        zip_longest(_expected(plan, spm_base), _execute(body)), 1
    ):
        pc, actual = emitted or (None, None)
        if actual != expected:
            location = f"0x{pc:x}" if pc is not None else "return"
            raise ValueError(
                f"device issue #{count} at {location}: expected {expected}, got {actual}"
            )
    return count
