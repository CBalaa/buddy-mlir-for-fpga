# RUN: c++ -std=c++17 -O2 %S/../../examples/BDLv1Mini/tools/replay.cpp -o %t.exe
# RUN: %PYTHON %s %t.exe %t.bin
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Build a one-MMA BIN without vendor files, RISC-V tools or an assembler."""

import json
import struct
import subprocess
import sys
from pathlib import Path

exe, image = sys.argv[1], Path(sys.argv[2])
patch15 = "--patch15" in sys.argv
panel = "--panel" in sys.argv
rvv_events = "--rvv-events" in sys.argv or panel
tables = 0x30000 if patch15 else 0x20000
data = bytearray(tables + 0x2400)
code = [0x00008F97]  # auipc x31,8, base of literal pool
pool = {}


def literal(value, rd=10):
    offset = pool.setdefault(value, len(pool) * 8)
    assert offset < 2048
    struct.pack_into("<Q", data, 0x8000 + offset, value)
    code.append(offset << 20 | 31 << 15 | 3 << 12 | rd << 7 | 3)  # ld


def write(address, value):
    literal(address & ~2047, 11)
    literal(value)
    offset = address & 2047
    code.append((offset >> 5) << 25 | (offset & 31) << 7 | 0x00A5A023)  # sw


def dma_reg(reg, value):
    literal(value)
    code.append(reg << 20 | 0x5000B)


def bind():
    literal(0x4010 if rvv_events else 0x4100)
    code.append(0x0005100B)


def consume():
    literal(1)
    if rvv_events:
        # v.wfe, v.clear, v.inquire a2, srli a2,a2,5, unbind from a2
        code.extend(
            [0x0805200B, 0x0C00200B, 0x0000260B, 0x00565613, 0x0006100B]
        )
    else:
        code.extend(
            [0x0025300B, 0x0030300B, 0x81102073, 0x00000613, 0x0006100B]
        )


# Two identity-mapped Sv39 leaves for the engine window and shared DDR.
spm = 0xA00000 if patch15 else 0x10000000
ddr = 0x80200000
for address, table, index in ((spm, tables + 4096, 0), (ddr, tables + 8192, 2)):
    root = 0x80000000 + table
    struct.pack_into("<Q", data, tables + 8 * index, root >> 2 | 1)
    slot = table + ((address >> 21) & 511) * 8
    struct.pack_into("<Q", data, slot, address >> 2 | 0xD7)
literal(0x8000000000080000 | (tables >> 12))
code.append(0x18051073)  # csrw satp,a0
write(0xC10010, spm)
write(0xC10018, spm + 0x3FFFF)
write(0xC1000C, 3 if patch15 else 1)
dma_reg(4, 0x10001)
dma_reg(5, 1)
dma_reg(14, 0)
for desc in range(4):
    elem, width = (1, 32) if desc < 2 else (4, 16)
    descriptor = (
        elem
        | 1 << 4
        | desc << 17
        | (ddr + desc * 4096) << 64
        | width << 128
        | 16 << 149
        | (width * elem) << 233
        | sum(1 << (317 + 16 * axis) for axis in range(5))
    )
    for offset in range(0, 64, 4):
        write(
            0xC50000 + desc * 64 + offset,
            descriptor >> (8 * offset) & 0xFFFFFFFF,
        )


def transfer(desc):
    bind()
    dma_reg(3, 16 << 16 | (32 if desc < 2 else 16))
    dma_reg(6, spm + desc * 4096)
    literal(0x1004 | desc << 4 | (0x8001 if desc == 3 else 0))
    code.extend([0x1800000B, 0x0CB5000B])  # DMA arrival and launch
    consume()


# Each output adds 32 * (-2) * (-3) to a repeated row of signed C values.
for i in range(128):
    write(ddr + i * 4, 0xFEFEFEFE)
    write(ddr + 4096 + i * 4, 0xFDFDFDFD)
for i in range(256):
    write(ddr + 8192 + i * 4, (0xFFFFFF38, 0x7FFFFFFF, 51)[i % 3])
literal(3 << 9)
code.extend(
    [0x30052073, 0x80205073, 0x80305073, 0x80405073 if panel else 0x8040D073]
)
for i in range(3):
    transfer(i)
code.append(0xD640002B)
literal(16)
code.extend([0xD605002B, 0xD625002B])
literal(32)
code.append(0xD615002B)
literal(0x40000008)
code.extend([0xA235002B, 0xA23500AB])
literal(0x40000020)
code.append(0xA215042B)
for desc, rd in enumerate((0, 17, 8)):
    literal(spm + desc * 4096)
    literal(32 if desc < 2 else 64, 11)
    code.append(0xA8B5002B | rd << 7)
code.append(0x9410042B)  # Acc0 += M0 * M1
literal(spm + 12288)
code.append(0xACB5042B)
bind()
code.append(0x0010300B)  # RVM arrival
consume()
if panel:
    # Four e32/m8 rows. Add C once more to the matrix result and publish E7.
    literal(64)
    code.append(0x0D357057)
    for i in range(4):
        literal(spm + 12288 + 256 * i)
        literal(spm + 8192 + 256 * i, 11)
        code.extend([0x02056407, 0x0205E807, 0x02880457, 0x02056427])
    event_start = len(code)
    literal(0x4010)
    code.extend([0x0705100B, 0x0070200B, 0x0470200B])
    literal(1)
    code.extend([0x0875200B, 0x0C70200B, 0x0070260B, 0x00565613, 0x0706100B])
    event_end = len(code)
    expected = (0xFFFFFF30, 190, 294)
else:
    literal(8, 11)
    for i in range(32):
        literal(spm + 12288 + 32 * i)
        code.extend([0x0D05F657, 0x02056407, 0x1E804457, 0x02056427])
    code.append(0x0FF0000F)
    expected = (0, 0, 243)
transfer(3)
literal(ddr + 12288, 11)
for i in range(256):
    code.append(i * 4 << 20 | 0x5E603)  # lwu a2,offset(a1)
    literal(expected[i % 3])
    code.extend([0x00A60463, 0x10500073])  # beq a2,a0,+8, else park
uart_start = len(code)
write(0x5000C, 0x83)
write(0x50000, 10)
write(0x50004, 0)
write(0x5000C, 3)
for ch in b"BDL BOOT\r\n":
    write(0x50000, ch)
if patch15:
    for region in range(8):
        guard = f"guard {region} {ddr + region * 4096:016x} {512:016x}\r\n"
        if region == 0:
            first_id = len(code) + 3 * len("guard ") + 1
        for ch in guard.encode():
            write(0x50000, ch)
    for ch in b"verify\r\n":
        write(0x50000, ch)
for ch in b"BDL PASS matched=256 guards=pass cycles=0x0000000000000000\r\n":
    write(0x50000, ch)
code.append(0x10500073)


def run(program, error=None, limit=10000, host_steps=0, mode=None):
    struct.pack_into(f"<{len(program)}I", data, 0, *program)
    image.write_bytes(data)
    command = [exe, image, str(limit)]
    if mode is not None:
        command.append(str(mode))
    result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    if error:
        assert result.returncode == 1 and error in result.stderr, result
        assert not result.stdout
    else:
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == {
            "matched": 256,
            "uart_divisor": 10,
            "guards": True,
            "mma": 1,
            "dma": 4,
            "rvv": 4 if panel else 32,
            "steps": len(code) - 256 + host_steps,
        }


if panel:
    run(code, mode=0)
    run(code, "wrong RVV completion mode")
    for replacement, error in (
        (0x13, "RVV setup"),  # missing write
        (0x80402673, "RVV setup"),  # csrr a2,0x804 only reads reset state
        (0x8040D073, "wrong RVV completion mode"),
    ):
        changed = code.copy()
        changed[code.index(0x80405073)] = replacement
        run(changed, error, mode=0)
    # A fence must not bypass the completion event before DMA reads D.
    run(
        code[:event_start] + [0x0FF0000F] + code[event_end:],
        "requires E7",
        mode=0,
    )
    changed = code.copy()
    changed[code.index(0x0470200B)] = 0x13
    run(changed, "missing v.arrive", mode=0)
    run(code[:-1] + [0x8040D073, code[-1]], "wrong RVV completion mode", mode=0)
    sys.exit(0)

if rvv_events:
    run(code)
    run(code, mode=1)
    run(code, "expected RVV completion mode 0 or 1", mode=2)
    changed = code.copy()
    changed[code.index(0x8040D073)] = 0x80405073
    run(changed, "ReLU requires RVV completion mode 1", mode=0)
    for word, replacement, error in (
        (0x0805200B, 0x0025300B, "wait count"),
        (0x0000260B, 0x81102073, "RVM clear"),
        (0x0000260B, 0x0000200B, "v.inquire"),
        (0x0000260B, 0x0005260B, "v.inquire source"),
        (0x00565613, 0x00000613, "dependent srli"),
        (0x00565613, 0x00665613, "dependent srli"),
        (0x0006100B, 0x0006900B, "matching Event unbind"),
        (0x8040D073, 0x13, "RVV setup"),
    ):
        changed = code.copy()
        changed[code.index(word)] = replacement
        run(changed, error)
    sys.exit(0)

if patch15:
    # An incorrect Host reset vector must fail before the first Device fetch.
    host = [
        0x00C002B7,  # lui t0, 0xc00
        0x00100313,  # li t1, 1
        0x01F31313,  # slli t1, t1, 31
        0x0062A823,  # sw t1, 16(t0)
        0x0002AA23,  # sw zero, 20(t0)
        0x0002A023,  # sw zero, 0(t0)
        0x0FF0000F,  # fence
        0x0002A623,  # sw zero, 12(t0)
        0x0FF0000F,  # fence
        0x0000006F,  # park
    ]
    struct.pack_into(f"<{len(host)}I", data, 0x20000, *host)
    run(code, host_steps=len(host))
    wrong_id = code.copy()
    wrong_id[first_id] = code[first_id + len(guard) * 3]
    run(wrong_id, "unexpected guard order")
    struct.pack_into("<I", data, 0x20000 + 12, 0x0002A823)
    run(code, "invalid Host device release")
    sys.exit(0)

subprocess.run([sys.executable, *sys.argv, "--patch15"], check=True)
subprocess.run([sys.executable, *sys.argv, "--rvv-events"], check=True)
subprocess.run([sys.executable, *sys.argv, "--panel"], check=True)
run(code)
# Two launches using the same descriptor before the first acknowledgment
# must fail even if the interpreter has already copied the payload.
pos = code.index(0x1800000B)
run(code[:pos] + code[pos : pos + 2] + code[pos:], "descriptor still in flight")
missing_divisor = code.copy()
missing_divisor[uart_start + 5] = 0x13  # omit DLL store
run(missing_divisor, "missing UART clock divisor")
for word, replacement, error in (
    (0x00E5000B, 0x13, "bypass"),
    (0x1800000B, 0x13, "missing arrival"),
    (0x0025300B, 0x0020300B, "wait count"),
    (0x0006100B, 0x0000100B, "Event control"),
    (0x81102073, 0x13, "Event binding"),
    (0xA8B508AB, 0xA8B500AB, "MMA operands"),
    (0x9410042B, 0x13, "missing UART PASS"),  # wrong answer
    (0x30052073, 0x13, "RVV setup"),
    (0x8040D073, 0x13, "RVV setup"),
    (0x0FF0000F, 0x13, "vector fence"),
):
    changed = code.copy()
    changed[code.index(word)] = replacement
    run(changed, error)
run([0x00007023], "store width")
run([0x00000013, 0xFFDFF06F], "step limit", limit=10)
run([0x0000006F], "stalled PC")
run([0xFFFFFFFF], "unsupported opcode")
run([0xFFF00513, 0x00054083], "DDR address")
run([0xFFF0300B], "Event ID")
run([0x00000000], "invalid c.addi4spn")

# Truncated and oversized files must fail before the first fetch.
for size in (len(data) - 1, len(data) + 1):
    image.write_bytes(bytes(size))
    rejected = subprocess.run([exe, image], capture_output=True, text=True)
    assert rejected.returncode == 1 and "0x22400-byte" in rejected.stderr
