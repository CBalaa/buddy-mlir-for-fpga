# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check resident panels, cross-tile ownership and GEMM arithmetic together."""

import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools")
)
from bdl_stream import Program
from inspect_plan import window

TOOLS = Path(sys.path[0])
BUILD = Path(os.environ["BUDDY_OPT"]).resolve().parents[1]
LLVM = Path(os.environ["LLVM_LIBS_DIR"]).resolve().parent


def compile_case(out, m, *options, k=1024):
    subprocess.run(
        [
            sys.executable,
            TOOLS / "bdl.py",
            "--build",
            BUILD,
            "--llvm",
            LLVM,
            "-o",
            out,
            "--shape",
            str(m),
            "128",
            str(k),
            "--layout",
            "nk",
            "--initial",
            "separate",
            "--pipeline",
            "both",
            "--order",
            "nm",
            "--queue-limits",
            "0",
            "1",
            "3",
            "--check-c",
            *options,
        ],
        check=True,
    )
    result = json.loads((out / "validation.json").read_text())
    assert result["plan_matches_emitted_program"]
    assert result["generated_c"]["guards"]
    assert result["generated_c"]["matched"] == result["matched"] == m * 128
    assert result["aref_replay"]["matched"] == m * 128
    assert result["simulations_by_queue_limit"].keys() == {"0", "1", "3"}
    assert "bdl.mapped_from" in (out / "kernel.planned.mlir").read_text()
    return result


def check_stream(plan):
    stream = Program(plan)
    tiles = stream.total
    stats = plan["stats"]
    assert (stream.mt, stream.nt, stream.panels) == (plan["m"] // 32, 2, 4)
    assert stats["spm_bytes"] == 120 * 1024
    # A is loaded per output, B once per stripe, C and D once per output.
    assert stats["dma_bytes"] == tiles * (32 * 1024 + 2 * 8192) + 128 * 1024
    assert stats["mma"] == 8 * 32 * tiles
    joined = plan.get("join_c_product", False)
    assert stats["sync"] == (6 if joined else 7) * tiles
    waits, dma, products, stores = Counter(), Counter(), Counter(), set()
    vectors = Counter()
    for _, m, n, op in stream:
        tile = stream.ordinal(m, n)
        name, reg = op["op"], op["reg"]
        if name == "event.wait":
            waits[tile, op["id"]] += 1
            if op["id"] in (0, 1):
                assert op["count"] == (4 if m == 0 else 2)
            elif op["id"] == 3:
                assert op["count"] == (2 if joined else 1)
        elif name.startswith("dma."):
            if op["role"] == "C":
                assert op["id"] == (3 if joined else 5)
            dma[tile, op["role"], op["panel"]] += 1
        elif name in ("rvm.mul", "rvm.mma"):
            if name == "rvm.mul" and tile:
                assert (tile - 1, reg) in stores
            assert (products[tile, reg] == 0) == (name == "rvm.mul")
            products[tile, reg] += 1
        elif name == "rvm.store":
            assert products[tile, reg] == 32
            stores.add((tile, reg))
        elif name == "rvv.add":
            vectors[tile] += op["count"]
    for t in range(tiles):
        assert all(waits[t, i] == 1 for i in (0, 1, 2, 3, 4, 7))
        assert waits[t, 5] == int(not joined)
        assert vectors[t] == 32 * 64
        assert all((t, r) in stores for r in range(8, 16))
        assert dma[t, "C", 0] == dma[t, "D", 0] == 1
        for k in range(4):
            assert dma[t, "A", k] == 1
            assert dma[t, "B", k] == int(t % stream.mt == 0)

    # At the last M of stripe 0, K0 of stripe 1 starts during the handoff.
    edge = list(window(plan, stream.mt - 1, 0, 0, 1))
    assert sum(r.op == "rvm.mul" and r.panel == "next/K0" for r in edge) == 8
    assert any("B[1,0]" in r.args and r.panel == "next" for r in edge)
    tail = list(window(plan, stream.mt - 1, 1, 2, 1))
    assert not any(r.panel.startswith("next") for r in tail)
    assert sum(r.op == "rvm.mma" and r.panel == "tile/K2" for r in tail) == 64
    assert sum(r.phase == "epilogue" and r.op == "rvv.add" for r in tail) == 8
    # The wait for low-half release must leave room to issue high-half work.
    arrive, wait = [
        r.seq
        for r in tail
        if r.args.startswith("E4") and r.op in ("rvm.arrive", "event.wait")
    ]
    assert any(arrive < r.seq < wait and r.op == "rvm.mma" for r in tail)


with tempfile.TemporaryDirectory(prefix="bdl-overlap-") as tmp:
    out = Path(tmp)
    # Ordinary lit runs need no vendor files. A standalone invocation can
    # also check the dynamic RV64 trace and execute the full self-test BIN.
    reference = os.environ.get("BDL_REFERENCE")
    for m in (32, 64):
        extra = (
            ["--reference", reference, "--check-bin"]
            if reference and m == 64
            else []
        )
        result = compile_case(
            out, m, "--panel-pipeline=overlap", "--timing-v2", *extra
        )
        plan = json.loads((out / "plan.json").read_text())
        assert plan["panel_pipeline"] == "overlap"
        assert (
            result["aref_replay"]["tiles"] == 2 * plan["phases"]["repetitions"]
        )
        check_stream(plan)
        timing = result["physical_v2"]
        assert timing["offline_estimate"] and not timing["board_run"]
        assert timing["source"] == ("dump" if extra else "plan")
        for counts in (*result["simulations_by_queue_limit"].values(), timing):
            for key in ("mma", "dma_bytes", "sync"):
                assert counts[key] == plan["stats"][key]
        if extra:
            replay = result["device"]["bin_replay"]
            assert replay["matched"] == 8192 and replay["guards"]
            assert (replay["mma"], replay["dma"], replay["rvv"]) == (
                1024,
                32,
                128,
            )

    # The input generator includes INT32_MAX + a positive dot product and
    # INT32_MIN + a negative one. Both schedules must match the i64 oracle.
    baseline = compile_case(out, 64, "--panel-pipeline=off")
    assert "panel_pipeline" not in baseline["plan"]
    assert result["result_sha256"] == baseline["result_sha256"]

    joined = compile_case(
        out, 64, "--panel-pipeline=overlap", "--join-c-product", "--timing-v2"
    )
    assert joined["result_sha256"] == baseline["result_sha256"]
    plan = json.loads((out / "plan.json").read_text())
    assert plan["join_c_product"]
    check_stream(plan)

    # Exercise a stripe transition with even and odd row counts. The last
    # row of an even stripe reads B in reverse, so prefetch must swap banks.
    for m in (64, 96):
        result = compile_case(
            out,
            m,
            "--panel-pipeline=overlap",
            "--early-event-arrive",
            "--reuse-b-registers",
        )
        if m == 64:
            assert result["result_sha256"] == baseline["result_sha256"]
        plan = json.loads((out / "plan.json").read_text())
        assert plan["reuse_b_registers"]
        stream = Program(plan)
        loads = Counter()
        arrivals = Counter()
        last = {}
        steps = 0
        for _, _, _, i in stream:
            op = i["op"]
            if op == "rvm.load":
                loads[i["role"]] += 1
                last[4] = steps
            elif op == "rvm.store":
                last[3] = steps
            elif op in ("rvm.mul", "rvm.mma"):
                steps += 1
            elif op == "rvm.arrive":
                assert steps == last[i["id"]]
                arrivals[i["id"]] += 1
        tiles = stream.total
        assert arrivals == {3: tiles, 4: tiles}
        assert loads == {"A": 64 * tiles, "B": 128 * tiles - 4 * (tiles - 2)}
        assert steps == 256 * tiles

    # Same lowering rules for short and long reductions. Check odd row
    # counts, both sides of a stripe boundary and the final tile.
    for k in (256, 512, 1024):
        compile_case(
            out,
            96,
            "--panel-pipeline=overlap",
            f"--panel-k={k // 4}",
            f"--tile-k={k // 4}",
            "--column-tail",
            "--join-c-product",
            "--reuse-b-registers",
            "--early-event-arrive",
            "--hoist-zero-slice",
            k=k,
        )
        plan = json.loads((out / "plan.json").read_text())
        assert plan["hoist_zero_slice"]
        assert plan["tk"] == k // 4
        assert plan["stats"]["sync"] == 36
        counts = Counter()
        for _, _, _, i in Program(plan):
            counts[i["op"], i["role"]] += 1
            if i["op"] == "event.wait" and i["id"] == 3:
                assert i["count"] == 2
        assert counts["rvm.load", "B"] == 6 * (k // 32) * 4 - 16

    # One M tile per stripe means there is no B register to inherit.
    compile_case(
        out,
        32,
        "--panel-pipeline=overlap",
        "--panel-k=64",
        "--tile-k=64",
        "--column-tail",
        "--join-c-product",
        "--reuse-b-registers",
        "--early-event-arrive",
        "--hoist-zero-slice",
        k=256,
    )
    plan = json.loads((out / "plan.json").read_text())
    assert (
        sum(
            i["op"] == "rvm.load" and i["role"] == "B"
            for *_, i in Program(plan)
        )
        == 64
    )

    # Early release and the invariant slice also work with two panels.
    compile_case(
        out,
        64,
        "--panel-pipeline=overlap",
        "--early-event-arrive",
        "--hoist-zero-slice",
        k=512,
    )
    plan = json.loads((out / "plan.json").read_text())
    assert plan["tk"] == 256 and plan["hoist_zero_slice"]
    assert plan["stats"]["sync"] == 4 * 7
    previous = None
    for *_, i in Program(plan):
        if i["op"] == "rvm.arrive":
            assert previous == {4: "rvm.load", 3: "rvm.store"}[i["id"]]
        if i["op"].startswith("rvm."):
            previous = i["op"]
