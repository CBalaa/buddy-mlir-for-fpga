# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Expand BDL issues to a physical E6 stream for offline timing.

The plan path expands the HAL commands and their required scalar handshakes.
The dump path first verifies the *entire* bdl_program against the plan, then
replays its actual scalar path, including control flow and address arithmetic.
Both retain logical SPM addresses and zero-based dynamic BDL task IDs. Setup
outside bdl_program (boot, descriptors, timing wrapper) is out of scope.
"""

from bdl_stream import dynamic_issues
from device_trace import REGISTERS, _execute, _parse, verify_trace


def _commands(plan):
    """One entry per accelerator or synchronization word, in issue order."""
    target = plan.get("target", {})
    h, w, k = (
        target.get("mma_" + dim, size) for dim, size in zip("mnk", (16, 16, 32))
    )
    tm, tn, tk = plan["tm"], plan["tn"], plan["tk"]
    vector = plan.get("event_consumer", "rvm") == "rvv"
    port = "v" if vector else "m"
    for task, (index, m, n, op) in enumerate(dynamic_issues(plan)):
        info = {"task": task, "m": m, "n": n, "plan_pc": index}
        kind = op["op"]
        if kind == "rvm.config":
            for i in range(20):
                yield dict(info, op="m.config", field=i)
        elif kind in ("dma.load", "dma.store"):
            desc = op["desc"]
            rows = tn if desc == 1 else tm
            stride = tk if desc < 2 else tn * 4
            info.update(event=op["id"], desc=desc, role=op["role"])
            for csr in (6, 3, 8, 9):
                yield dict(info, op="dma.prepare", csr=csr)
            yield dict(info, op="dma.event")
            if desc >= 2 and plan.get("direct_cd"):
                # Coordinates are elements. SPM is still dense, while DDR
                # rows retain the full matrix pitch in bytes.
                info.update(row=m * tm, col=n * tn, ddr_stride=4 * plan["n"])
            yield dict(
                info,
                op=kind,
                addr=op["addr"],
                rows=rows,
                stride=stride,
                bytes=rows * stride,
            )
        elif kind in ("rvm.load", "rvm.store"):
            role = op["role"]
            if kind == "rvm.store" and plan.get("panel_pipeline") == "overlap":
                role = "P"
            rows = w if role == "B" else h
            row_bytes = k if role in ("A", "B") else w * 4
            yield dict(
                info,
                op="m." + kind[4:],
                reg=op["reg"],
                role=role,
                addr=op["addr"],
                stride=op["stride"],
                rows=rows,
                bytes=rows * row_bytes,
            )
        elif kind in ("rvm.mma", "rvm.mul"):
            if kind == "rvm.mul":
                info["overwrite"] = True
            yield dict(
                info,
                op="m.mma",
                reg=op["reg"],
                lhs=op["lhs"],
                rhs=op["rhs"],
                work=h * w * k,
            )
        elif kind == "rvv.add":
            yield dict(info, op="v.setvl", work=64)
            for offset in range(0, op["count"] * 4, 256):
                row = dict(info, work=64, bytes=256, rows=1, stride=256)
                yield dict(
                    row, op="v.load", reg=8, addr=op["lhs"] + offset, role="P"
                )
                yield dict(
                    row, op="v.load", reg=16, addr=op["rhs"] + offset, role="C"
                )
                yield dict(info, op="v.add", reg=8, lhs=8, rhs=16, work=64)
                yield dict(
                    row, op="v.store", reg=8, addr=op["addr"] + offset, role="D"
                )
        elif kind == "rvv.arrive":
            yield dict(info, op="v.inquire", event=op["id"], master=True)
            yield dict(info, op="v.arrive", event=op["id"])
        elif kind == "rvv.relu":
            for i in range(0, op["count"], 8):
                vl = min(8, op["count"] - i)
                chunk = dict(info, work=vl)
                memory = dict(
                    chunk,
                    addr=op["addr"] + 4 * i,
                    role="D",
                    reg=8,
                    rows=1,
                    bytes=4 * vl,
                    stride=4 * vl,
                )
                yield dict(chunk, op="v.setvl")
                yield dict(memory, op="v.load")
                yield dict(chunk, op="v.max", reg=8, lhs=8)
                yield dict(memory, op="v.store")
        elif kind == "rvv.fence":
            yield dict(info, op="fence")
        elif kind in ("event.bind", "event.unbind"):
            yield dict(info, op=kind, event=op["id"])
        elif kind == "event.wait":
            yield dict(
                info, op=port + ".wfe", event=op["id"], count=op["count"]
            )
        elif kind == "event.clear":
            yield dict(info, op=port + ".clear", event=op["id"])
        elif kind == "event.ack":
            yield dict(
                info, op="v.inquire" if vector else "m.csr", event=op["id"]
            )
        elif kind == "rvm.arrive":
            yield dict(info, op="m.arrive", event=op["id"])
        else:
            raise ValueError(f"unknown BDL physical issue {kind}")


def _planned(plan):
    # Only include scalar instructions required by the event ABI. Other
    # register allocations, spills, loop and address costs need a real dump.
    vector = plan.get("event_consumer", "rvm") == "rvv"
    for issue in _commands(plan):
        if issue["op"] == "v.inquire" and not issue.get("master"):
            issue["dst"] = "ack"
        if issue["op"] == "event.unbind":
            yield {
                "op": "scalar",
                "task": None,
                "m": issue["m"],
                "n": issue["n"],
                "mnemonic": "srli" if vector else "li",
                "src": ["ack"] if vector else [],
                "dst": "ack",
            }
            issue["src"] = ["ack"]
        yield issue


def _operands(word, mnemonic, args, issue):
    """Scalar register operands only. Matrix and vector register IDs are distinct."""
    if issue is not None:
        op = issue["op"]
        src = []
        dst = None
        if op in ("m.load", "m.store"):
            src = [REGISTERS[(word >> shift) & 31] for shift in (15, 20)]
        elif op not in ("m.mma", "v.max", "v.add", "fence", "m.csr"):
            src = [REGISTERS[(word >> 15) & 31]]
        if op in ("v.setvl", "v.inquire"):
            dst = REGISTERS[(word >> 7) & 31]
    elif mnemonic in ("ret", "j", "nop"):
        src, dst = (["ra"] if mnemonic == "ret" else []), None
    elif mnemonic in ("sd", "sw"):
        src, dst = ["sp", args[0]], None
    elif mnemonic in ("ld", "lw", "lwu"):
        src, dst = ["sp"], args[0]
    elif mnemonic.startswith("b"):
        src, dst = args[:-1], None
    else:
        src, dst = args[1:], args[0]
    return [name for name in src if name in REGISTERS and name != "zero"], dst


def _decoded(code, pc, issue=None, *, tile=None, taken=None):
    end, word, mnemonic, args = code[pc]
    src, dst = _operands(word, mnemonic, args, issue)
    if issue is None:
        m, n = tile
        issue = {"task": None, "m": m, "n": n, "op": "scalar"}
        if taken is not None:
            issue.update(op="branch", taken=taken)
            if mnemonic != "ret":
                issue["target"] = int(args[-1], 16)
    issue.update(
        pc=pc, word=word, mnemonic=mnemonic, compressed=end - pc == 2, src=src
    )
    if dst and dst != "zero":
        issue["dst"] = dst
    return issue


def expand(plan, dump=None, *, spm_base=0x10000000):
    """Yield plan estimates or the verified execution path of a kernel.dump.

    Extra scalar instructions have task=None and use the next issue's tile
    for grouping. The function epilogue stays with the last issued tile.
    """
    if plan.get("event_consumer", "rvm") not in ("rvm", "rvv"):
        raise ValueError("unknown BDL event consumer")
    if dump is None:
        yield from _planned(plan)
        return

    from device import _program

    body = _program(dump.read_text())
    verify_trace(body, plan, spm_base=spm_base)
    code = _parse(body)
    pending = []

    def collect(pc, taken):
        pending.append((pc, taken))

    # Buffer at most one scalar gap, never a whole execution trace.
    path = _execute(body, on_scalar=collect)
    tile = (0, 0)
    for issue, (pc, _) in zip(_commands(plan), path, strict=True):
        tile = issue["m"], issue["n"]
        for address, taken in pending:
            yield _decoded(code, address, tile=tile, taken=taken)
        pending.clear()
        yield _decoded(code, pc, issue)
    for address, taken in pending:
        yield _decoded(code, address, tile=tile, taken=taken)
