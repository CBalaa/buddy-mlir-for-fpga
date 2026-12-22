# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Exercise the timed-call decoder without a third-party library archive."""

import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples/BDLv1Mini/tools")
)
from patch15_compare import _samples, distance
from patch15_library import _check_events, _image, _walk, expand


def reject(action, message):
    try:
        action()
    except ValueError as ex:
        assert message in str(ex), ex
    else:
        raise AssertionError(f"missing failure for {message}")


def package(body, corrupt=False):
    # Encode a synthetic call + timed return and one entry per traversal tile.
    words = [0xB00020F3, 0x008000EF, 0xB00021F3, *body, 0x8067] + list(
        range(64)
    )
    labels = {
        0: "_start",
        1: "timed_call",
        2: "timed_resume",
        3: "gemm_ordinary",
        len(body) + 3: "kernel_ret",
    }
    lines = []
    for index, word in enumerate(words):
        pc = 0x2000 + index * 4
        if index in labels:
            lines.append(f"{pc:x} <{labels[index]}>:")
        lines.append(f" {pc:x}: {word:08x} .4byte")
    if corrupt:
        words[-1] ^= 1
    data = BytesIO()
    with ZipFile(data, "w") as z:
        z.writestr("int8-int32/256/candidate.dump", "\n".join(lines))
        z.writestr(
            "int8-int32/256/candidate.bin",
            b"".join(w.to_bytes(4, "little") for w in words),
        )
    return data


def replay(body):
    return list(_check_events(_walk(*_image(package(body)))))


# Two iterations of an actual RV64 branch. Read the first table entry into
# the return register to establish successful completion.
loop = [
    0x00200293,  # li t0, 2
    0xFFF28293,  # addi t0, t0, -1
    0xFE029EE3,  # bnez t0, -4
    0x00000597,  # auipc a1, 0
    0x00C5A503,  # lw a0, 12(a1)
]
issues = replay(loop)
assert [i["taken"] for i in issues if i["op"] == "branch"] == [
    True,
    True,
    False,
    True,
]
assert issues[-2]["src"] == ["a1"] and issues[-2]["dst"] == "a0"
reject(lambda: _image(package(loop, corrupt=True)), "dump/BIN mismatch")
reject(lambda: replay(loop[:-1] + [0x0005A503]), "outside traversal table")
reject(lambda: replay([0xFF9FF06F]), "branch outside")
reject(lambda: list(expand(package(loop))), "instruction counts")


# One generation with two independent input transfers. Substitute only the
# immediate fields so the protocol is checked through actual register updates.
def li(reg, n):
    return (n << 20) | (reg << 7) | 0x13


def write(csr, src):
    return (csr << 20) | (src << 15) | 0x0B


bind = [0x000042B7, li(5, 16) | (5 << 15), 0x2900B]
loads = []
for addr, desc in ((0xA01000, 0), (0xA03000, 1)):
    loads.extend(
        [
            addr | 0x2B7,
            write(6, 5),
            0x002002B7,
            li(5, 256) | (5 << 15),
            write(3, 5),
            write(8, 0),
            write(0x180, 0),
            0x12B7,
            li(5, 4 | (desc << 4)) | (5 << 15),
            write(0xCB, 5),
        ]
    )
ack = [0x0802A00B, 0x0C00200B, 0x230B, 0x00535313, 0x3100B]
matrix = [
    0x00A032B7,  # B tile
    li(6, 256),
    0xA862892B,  # load B to M2
    0x9420042B,  # MMA M0, M2 into Acc8
    li(10, 0),
]
body = bind + loads + [li(5, 2)] + ack + matrix
issues = replay(body)
dma = [i for i in issues if i["op"] == "dma.load"]
assert [(i["role"], i["bytes"]) for i in dma] == [("A", 8192), ("B", 8192)]
assert [i["addr"] for i in dma] == [0xA01000, 0xA03000]
assert issues[-4]["role"] == "B" and issues[-4]["reg"] == 2
assert issues[-4]["bytes"] == 512 and issues[-4]["stride"] == 256
assert issues[-3]["rhs"] == 2 and issues[-3]["work"] == 8192
assert issues[-3]["reg"] == 8 and issues[-3]["lhs"] == 0
reject(lambda: replay(bind + bind + loads), "invalid event.bind")
reject(lambda: replay(bind + loads + [li(5, 3)] + ack), "invalid v.wfe")
reject(lambda: replay(bind + loads + [li(10, 0)]), "outstanding")
reject(
    lambda: replay(bind + loads + [li(5, 2)] + ack[:-1] + [0x100B]),
    "matching Event",
)

# Archive qualification and issue-distance summaries use the same rules on
# real dumps. A status of completed alone cannot qualify an observation.
library = "GEMM_SCALE PASS format=int8-int32 n=256 cycles=0xff matched=65536 guards=pass"
assert _samples(library, True) == [255]
reject(lambda: _samples(library + "\nFAIL", True), "UART verdict")
reject(lambda: _samples("completed", True), "UART verdict")
buddy = "".join(f"guard {i} ok\n" for i in range(8))
buddy += (
    "warm=1 samples 10 11 12\nBDL PASS matched=65536 guards=pass cycles=0x10"
)
assert _samples(buddy, False) == [16, 17, 18]
reject(
    lambda: _samples(buddy.replace("guard 7", "guard 6"), False), "guard checks"
)
reject(lambda: _samples(buddy.replace("0x10", "0x11"), False), "warm samples")
arrival = {"op": "m.arrive", "event": 2}
wait = {"op": "v.wfe", "event": 2, "count": 1}
path = [arrival, {"op": "m.mma"}, {"op": "v.wfe", "event": 1}, wait] * 63
result = distance([*path, arrival, wait])
assert result["event"] == 2 and result["count"] == 64
assert result["histograms"]["mma"] == {0: 1, 1: 63}
assert result["histograms"]["instructions"] == {0: 1, 2: 63}
reject(lambda: distance(path[:-1]), "incomplete matrix drain")
