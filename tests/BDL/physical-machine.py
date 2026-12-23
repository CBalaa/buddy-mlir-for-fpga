# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Patch15 instruction model. Model credit can never prove a dependency."""

import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples/BDLv1Mini/tools")
)
from physical_machine import configuration, simulate_stream


def reject(fn, text):
    try:
        fn()
    except ValueError as exc:
        assert text in str(exc), exc
    else:
        raise AssertionError(text)


for key, value in (
    ("rvm_fifo", 0),
    ("rvv_fifo", True),
    ("advance_window", -1),
    ("matrix_load_tail", -1),
    ("matrix_load_tail", True),
    ("dma_completed", "wrong"),
    ("matrix_completed", "accept"),
    ("guess", 1),
):
    reject(
        lambda key=key, value=value: configuration({key: value}),
        "Completed" if key.endswith("_completed") else key,
    )


wait = {"op": "m.wfe", "event": 0}
load = {"op": "m.load", "addr": 0, "reg": 0, "bytes": 512}
mma = {"op": "m.mma", "reg": 8, "lhs": 0, "rhs": 1, "work": 8192}
dma = {"op": "dma.load", "addr": 65536, "bytes": 1024, "event": 1}
kick = [{"op": "dma.event", "event": 1}, dma]
alu = {"op": "v.max", "reg": 9, "work": 8}
vl = {"op": "v.load", "addr": 131072, "bytes": 32, "reg": 8}
vs = dict(vl, op="v.store")
nop = {"op": "scalar"}
release = 2000


def run(stream, **options):
    return simulate_stream(
        stream, options, arrivals={0: [release], 9: [release + 1]}
    )["instructions"]


for loads, adds in [(1, 13), (8, 6), (14, 0)]:
    for extra in (0, 1):
        for compressed in (True, False):
            chain = [dict(nop, src=["t0"], dst="t0", compressed=compressed)] * (
                adds + extra
            )
            rows = run([wait] + [load] * loads + chain + kick)
            first = rows[1]
            assert (
                first["accept"]
                < release
                <= first["dispatch"]
                < first["completed"]
                < first["finish"]
            )
            assert rows[0]["completed"] < rows[0]["finish"]
            assert (rows[-1]["event_time"] < release) == (not extra)
            assert rows[-1]["retire"] >= first["completed"]
            assert max(i["outstanding"] for i in rows) == 16

# Separate FIFO and E6 backpressure. The queue is released at dispatch.
for options, reason in [
    ({"advance_window": 40, "rvm_fifo": 4}, "rvm_fifo"),
    ({"advance_window": 4, "rvm_fifo": 40}, "e6_window"),
]:
    rows = run([wait] + [load] * 5, **options)
    assert rows[-2]["issue"] < release <= rows[-1]["issue"]
    assert rows[-1]["stalls"][reason] > 0

for stream, early in [
    ([wait, vl], True),
    ([wait, load, alu], True),
    ([wait, load, vl], False),
    ([wait, {"op": "m.clear", "event": 0}, vl], False),
    ([wait, {"op": "m.csr"}], False),
]:
    assert (run(stream + kick)[-1]["event_time"] < release) == early
for stream, early in [
    ([vl, vs], True),
    ([vl, nop, vs], True),
    ([vl, alu], True),
    ([alu, vl, vs], True),
    ([vl, alu, vs], False),
    ([vl, alu, vl], False),
]:
    rows = run([{"op": "v.wfe", "event": 9}, *stream, *kick])
    assert (rows[-1]["event_time"] < release) == early

arrive = {"op": "m.arrive", "event": 1}
prefix = [load, mma, arrive, dict(load, reg=2, addr=65536)]
a, b, c, d = run(prefix)
assert b["start"] >= a["finish"] and b["completed"] < b["finish"]
assert c["covers_through"] == 1 and c["event_time"] > b["finish"]
assert c["arrive_pending"] == c["start"] - c["dispatch"]
assert "rvm_drain" not in c.get("resource_delays", {})
assert (
    d["start"] < b["finish"] <= run(prefix, drain_on_arrive=True)[-1]["start"]
)
assert run(prefix + [{"op": "fence"}])[-1]["start"] >= max(
    c["finish"], d["finish"]
)
assert run([dma, {"op": "fence"}])[-1]["finish"] < run([dma])[0]["finish"]

# WAW, RAW, WAR and distinct independent accumulator initiation.
a, b, c, d, e = run([load, load, mma, dict(mma, reg=9), load])
assert a["finish"] <= b["start"] and b["finish"] <= c["start"]
assert c["start"] < d["start"] < c["finish"]
assert e["start"] >= d["port_free"]
a, b = run([mma, mma])
assert b["start"] >= a["finish"]
assert run([mma] * 9)[-1]["finish"] - run([mma])[0]["finish"] == 8 * 36

# Patch15 Load timing experiment. The same bank and port can service
# independent loads while the first register write is still pending.
profile = Path(sys.path[0]).parent / "machines/bdl-v2-load13.json"
assert configuration(profile) == dict(configuration(), matrix_load_tail=13)
pair = [load, dict(load, bytes=1024, reg=8), mma]
assert run(pair) == run(pair, matrix_load_tail=0)
assert [i["finish"] for i in run(pair)] == [16, 48, 84]
timed = simulate_stream(pair, profile)
a, b, c = timed["instructions"]
assert a["port_free"] == b["start"] == 16 and a["finish"] == 29
assert b["port_free"] == 48 and b["finish"] == c["start"] == 61
assert timed["metrics"]["unit_busy_cycles"]["m.load"] == 48
assert timed["metrics"]["stalls"]["bank_conflict"] == 0
assert a["completed"] == a["dispatch"] + 1
assert run([load, load], matrix_load_tail=13)[1]["start"] == 29
a, b = run([load, arrive], matrix_load_tail=13, matrix_completed="finish")
assert a["completed"] == a["finish"] == b["start"] == 29
assert b["event_time"] > a["finish"]

store = dict(dma, op="dma.store", addr=0, event=2)
assert run([dma, store])[1]["start"] < run([dma])[0]["finish"]
for other, opt in [
    (dma, {}),
    (store, {"separate_dma_directions": False}),
    (dict(store, addr=dma["addr"]), {}),
]:
    a, b = run([dma, other], **opt)
    assert b["start"] >= a["finish"]
assert (
    run([dma] * 3, dma_inflight=1, dma_fifo=1)[-1]["issue"]
    >= run([dma])[0]["finish"]
)

# After a local vector wait the decoder fills before the VIB backs up.
rows = run([{"op": "v.wfe", "event": 9}] + [alu] * 7, rvv_decoder=4, rvv_fifo=2)
assert rows[4]["decode"] < release <= rows[4]["dispatch"]
assert rows[6]["accept"] < release <= rows[5]["decode"]
assert rows[7]["stalls"]["rvv_fifo"] > 0


# Separate ports and issue gaps in a probe do not relax correctness checks.
def event_cycle(port):
    return [
        {"op": "event.bind", "event": 1},
        dma,
        {"op": port + ".wfe", "event": 1},
        load,
        nop,
        {"op": port + ".clear", "event": 1},
        {"op": "m.csr" if port == "m" else "v.inquire", "event": 1},
        {"op": "event.unbind", "event": 1},
    ]


cycle = event_cycle("m")
out = simulate_stream(cycle + event_cycle("v"), complete=True)
rows = out["instructions"]
assert rows[8]["generation"] == 1 and rows[8]["issue"] >= rows[7]["finish"]
assert rows[2]["event_time"] == rows[1]["event_time"] < rows[3]["start"]
assert rows[1]["completed"] < rows[1]["finish"]
for program, error in [
    ([{"op": "event.bind", "event": 0}, wait, dma], "future producer"),
    (cycle[1:], "unbound"),
    (cycle[:-1] + cycle[-2:], "acknowledgement"),
    (cycle[:-2] + [{"op": "v.inquire", "event": 1}], "acknowledgement"),
    ([cycle[0]] * 2, "rebound"),
    ([cycle[0], dma, dict(wait, event=1, count=2)], "count"),
    (cycle[:3] + [{"op": "v.clear", "event": 1}], "clear"),
    (cycle[:-2] + [cycle[-1]], "acknowledgement"),
    (cycle[:-1], "open Event"),
    ([{"op": "event.bind", "event": 64}], "range"),
]:
    reject(
        lambda program=program: simulate_stream(program, complete=True), error
    )
