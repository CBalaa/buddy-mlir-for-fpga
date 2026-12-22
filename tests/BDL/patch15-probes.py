# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Offline regression for the Patch15 probe decoder and release observations."""

import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples/BDLv1Mini/tools")
)
import patch15_probes as probes

WFE, LOAD, MMA = 0x0025B00B, 0xA8D6002B, 0x9410042B
PREP = [0x0067000B, 0x0037800B, 0x008E800B, 0x009E800B]
KICK = [0x1810000B, 0x0CB8000B]
ADD, C_ADD = 0x00180813, 0x0805
MAX, VLOAD, VARRIVE = 0x1E804457, 0x0208E407, 0x0410200B
GATE, MAX10, LOAD10 = 0x0895A00B, 0x1E904557, 0x0208E507
CASE = {"delay": 8000, "ready": 0, "target": "kick", "name": "issue_m1_kick"}


def reject(action, reason):
    try:
        action()
    except ValueError as e:
        assert reason in str(e), str(e)
    else:
        raise AssertionError(f"expected {reason}")


def before(words, config=None):
    return probes.predict([WFE, *words], CASE, "depth2", config)


for n, extra in [(10, PREP), (14, []), (10, [0x13] * 4)]:
    assert before([LOAD] * n + extra + KICK)["e1"] == 1
    assert before([LOAD] * (n + 1) + extra + KICK)["e1"] == 0

# Job 49924 compares the same data dependency in 32-bit, 16-bit and mixed code.
for n, adds in [(1, 13), (8, 6)]:
    for pair in [(ADD, ADD), (C_ADD, C_ADD), (C_ADD, ADD)]:
        body = [LOAD] * n + list(pair * 7)[:adds]
        assert before(body + KICK)["e1"] == 1
        assert before(body + KICK, {"advance_window": 15})["e1"] == 0
        assert before(body + [pair[adds % 2]] + KICK)["e1"] == 0

assert before([LOAD] * 17 + KICK) == {
    "accept": 17,
    "dispatch": 1,
    "fifo": 16,
    "cpu": 1,
    "mem": 0,
    "e1": 0,
}
assert before([LOAD] * 5 + KICK, {"rvm_fifo": 4})["fifo"] == 4
assert before([LOAD, MMA, MAX, VARRIVE])["e1"] == 1
assert before([LOAD, MMA, VLOAD, MAX, VARRIVE])["e1"] == 0
assert (
    before([LOAD, MMA, VLOAD, MAX, VARRIVE], {"rvv_memory_gate": False})["e1"]
    == 1
)
assert before([0x81102073, LOAD, *KICK])["accept"] == 2
assert before([0x0030300B, 0x81102073, LOAD, *KICK])["accept"] == 2
assert (
    probes.predict([0x0805A00B, 0x0290B4D7, LOAD], CASE, "reverse")["mem"] == 1
)
assert (
    probes.predict([0x0895A00B, WFE, LOAD, VLOAD], CASE, "vgate")[
        "decoder_present"
    ]
    == 0
)

# When E0 is itself a DMA load, only the opposite direction has independent
# transfer capacity. An absent E8 does not tell us when the second load issued.
pair = [*PREP, 0x1880000B, KICK[1]]
program = [WFE, LOAD, MMA, *pair, MAX, VARRIVE]
for target, e8 in [("ald", 0), ("storealu", 1)]:
    natural = {**CASE, "delay": 1300, "target": target}
    outcome = probes.predict(program, natural, "natural")
    assert outcome["e8"] == e8 and outcome["e1"] == 1

vmax, load = probes.instructions([MAX10, LOAD10], CASE, False)
assert (vmax["op"], vmax["reg"], vmax["lhs"]) == ("v.max", 10, 9)
assert (load["op"], load["reg"], load["addr"]) == ("v.load", 10, 0xA00800)
for tag in ("vector", "third"):
    outcome = probes.predict(
        [GATE, WFE, *pair, VLOAD, MAX10, VARRIVE], CASE, tag
    )
    assert outcome["decoder_present"] == 1
    assert outcome["e8"] == 1 and outcome["e1"] == 0

# Verify a self-contained, synthetic single-condition archive. The second
# copy mimics an optional extension with a distinct checksummed manifest.
WORDS = [WFE, LOAD, ADD, C_ADD, *KICK]
DUMP = """0000 <_start>:
0000 <issue_m1_kick_begin>:
0000: 0025b00b
0004: a8d6002b
0008: 00180813
000c: 0805
000e: 1810000b
0012: 0cb8000b

0016 <issue_m1_kick_marker>:
"""
BINARY = b"".join(x.to_bytes(2 if x == C_ADD else 4, "little") for x in WORDS)
assert probes.bodies(DUMP, BINARY)[CASE["name"]] == WORDS
reject(lambda: probes.bodies(DUMP, BINARY[:-1]), "dump/BIN")
reject(lambda: probes.bodies(DUMP.replace("0016", "0018"), BINARY), "missing")
reject(lambda: before([0xFFFFFFFF]), "unknown probe instruction")
reject(lambda: before(KICK[1:]), "LAUNCH without")


def fixture(root, tag, count):
    binary, dump = BINARY, DUMP
    if tag in probes.VECTOR_GROUPS:
        words = [GATE, WFE, *pair, MAX10, MAX, MAX, VARRIVE]
        binary = b"".join(x.to_bytes(4, "little") for x in words)
        dump = "0000 <_start>:\n0000 <issue_m1_kick_begin>:\n"
        dump += "".join(f"{4 * i:04x}: {x:08x}\n" for i, x in enumerate(words))
        dump += f"{len(binary):04x} <issue_m1_kick_marker>:\n"
    lines = ["BDL BOOT"]
    for i in range(count):
        row = [0] * 56
        row[0], row[1], row[19] = i, i // 3, 1
        row[-22], row[-19], row[-18], row[-15] = 1, 2, 1, 1
        row[-7] = row[-3] = 2
        if tag in probes.VECTOR_GROUPS:
            row[18], row[19], row[27], row[30] = 73, 0, 1721, 1
            row[-22], row[-19] = 0, 1
        lines.append("P " + " ".join(map(str, row)))
    lines.append(
        f"X PASS trials={count} matched={count * 256} dma=pass "
        "rvv=pass scalar=pass guards=pass snapshots=pass"
    )
    uart = "\n".join(lines).encode()
    summary = {
        "hardware": {"release": "ra-hl28-patch15"},
        "configMatched": True,
        "serviceStatus": "completed",
        "errors": [],
        "capturedBinMatched": True,
        "verdict": "PASS",
        "seq": 0,
        "binSha256": hashlib.sha256(binary).hexdigest(),
        "uartSha256": hashlib.sha256(uart).hexdigest(),
    }
    files = {
        "board/summary.json": json.dumps(summary).encode(),
        "board/uart.txt": uart,
        "board/archived.bin": binary,
        "kernel.bin": binary,
        "kernel.dump": dump.encode(),
        "cases.json": json.dumps([CASE] * (count // 3)).encode(),
    }
    (root / tag / "board").mkdir(parents=True)
    entries = []
    for filename, data in files.items():
        (root / tag / filename).write_bytes(data)
        entries.append(f"{hashlib.sha256(data).hexdigest()}  {tag}/{filename}")
    with (root / "SHA256SUMS").open("a") as manifest:
        manifest.write("\n".join(entries) + "\n")
    return uart.decode()


with (
    TemporaryDirectory() as tmp,
    patch.dict(probes.GROUPS, {"depth2": 3}, clear=True),
):
    root = Path(tmp)
    uart = fixture(root, "depth2", 3)
    fixture(root / "v2", "compressed", 180)
    reject(lambda: probes.read_trials(uart + "\nFAIL", [CASE], 3), "self-check")
    reject(
        lambda: probes.read_trials(uart.replace("P 2", "X 2"), [CASE], 3),
        "incomplete",
    )
    assert probes.evaluate(root)["totals"]["matched"] == 3
    assert (
        probes.evaluate(root, {"advance_window": 4})["totals"]["mismatched"]
        == 3
    )
    result = probes.evaluate(root, compressed=root / "v2")
    assert result["totals"]["matched"] == 183
    assert result["groups"]["compressed"]["trials"] == 180
    with patch.dict(probes.VECTOR_GROUPS, {"vector": 3, "third": 3}):
        fixture(root / "v2", "vector", 3)
        fixture(root / "v2", "third", 3)
        result = probes.evaluate(root, vector=root / "v2")
        assert result["totals"]["matched"] == 9
        assert result["fields"]["decoder_present"]["seen"] == 6
        assert result["fields"]["decoder_occupancy"]["matched"] == 6
        limited = probes.evaluate(root, {"rvv_decoder": 3}, vector=root / "v2")
        assert limited["fields"]["decoder_occupancy"]["mismatched"] == 6
        assert result["conditions"][-1]["observed"][0]["decoder_occupancy"] == 4
    (root / "depth2/kernel.bin").write_bytes(b"")
    reject(lambda: probes.evaluate(root), "checksum mismatch")
