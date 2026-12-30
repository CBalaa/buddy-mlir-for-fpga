# RUN: %PYTHON %s %S/Inputs
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Reschedule low-level BDL and check the retained first-K suffix statically.

No ARef pass, numerical kernel, warm-up execution or device model is used.
"""

import argparse
import hashlib
import json
import os
import runpy
import subprocess
from pathlib import Path


def suffix(plan):
    rows, cols = plan["tm"] // 16, plan["tn"] // 16
    leading = plan["acc_handoff"]
    current, guard = [], None
    for item in plan["program"]:
        if item["op"] == "tile.begin":
            guard = item["delta"]
        elif item["op"] == "tile.end":
            guard = None
        elif guard is None and item["op"].startswith("rvm."):
            current.append(item)
    first = [item for item in current if item["op"] == "rvm.mma"][: rows * cols]
    prefix = [8 + r * cols + c for c in range(leading) for r in range(rows)]
    tail = [8 + r * cols + c for r in range(rows) for c in range(leading, cols)]
    assert [item["reg"] for item in first] == prefix + tail
    assert prefix == [8, 12, 9, 13], "preserve the first four current MMAs"
    seeds = [
        item["reg"]
        for item in current
        if item["op"] == "rvm.load" and item["role"] == "C"
    ]
    assert seeds == prefix + tail, "C seeds must match the first reader order"
    positions = {id(item): index for index, item in enumerate(current)}
    base = {
        item["role"]: item["addr"]
        for item in plan["resources"]["spm"]
        if item["slot"] == 0
    }
    a0 = next(
        item
        for item in current
        if item["op"] == "rvm.load"
        and item["role"] == "A"
        and item["addr"] == base["A"] + 32
    )
    b2 = next(
        item
        for item in current
        if item["op"] == "rvm.load"
        and item["role"] == "B"
        and item["addr"] == base["B"] + leading * 16 * plan["tk"] + 32
    )
    assert positions[id(a0)] < positions[id(b2)], "next A0 must precede next B2"
    for item in first:
        if item["reg"] < 8 + cols:
            assert positions[id(item)] < positions[id(a0)]
    # Both first-K readers of every B must precede its actual next-K load.
    for column in range(cols):
        reload = next(
            item
            for item in current
            if item["op"] == "rvm.load"
            and item["role"] == "B"
            and item["addr"] == base["B"] + column * 16 * plan["tk"] + 32
        )
        readers = [item for item in first if (item["reg"] - 8) % cols == column]
        assert len(readers) == rows
        assert all(
            positions[id(item)] < positions[id(reload)] for item in readers
        )
    return {
        "first_k_accumulators": prefix + tail,
        "next_A0_before_next_B2": True,
    }


def check(inputs, opt, driver, helpers):
    residency = runpy.run_path(str(helpers / "k-residency.py"))
    tail = runpy.run_path(str(helpers / "column-tail.py"))
    entry = runpy.run_path(str(helpers / "prologue-split.py"))

    def run(source, *passes, tool=opt):
        return subprocess.run(
            [str(tool), *passes],
            input=source,
            text=True,
            capture_output=True,
            check=True,
        )

    def verify(source):
        return json.loads(
            run(
                source, "--bdl-verify", "--bdl-print-plan", "-o", os.devnull
            ).stderr
        )

    def emit(source):
        return run(
            source, "--bdl-to-c", tool=opt.with_name("buddy-translate")
        ).stdout

    def schedule(source, **sizes):
        return subprocess.check_output(
            [
                str(driver),
                str(source),
                *[f"--{key}={value}" for key, value in sizes.items()],
            ],
            text=True,
        )

    checked, sample = [], None
    for k in (128, 256):
        fixture = inputs / (
            "k-residency-min-k.mlir" if k == 128 else "k-residency.mlir"
        )
        for m_blocks in (2, 3, 4, 5):
            for n_stripes in (2, 3, 4):
                source = schedule(fixture, m=m_blocks * 32, n=n_stripes * 64)
                plan, c = verify(source), emit(source)
                shape = suffix(plan)
                # Exact ownership, K coverage and all B reader sets are
                # reconstructed independently of the scheduler.
                physical = residency["prove_physical_operands"](plan)
                addresses = residency["prove_c"](plan, c)
                # A cold or subsequent entry uses the same one-time
                # producers and resets its loop-local stage and stripe.
                public = entry["function_body"](c, "bdl_program")
                body = entry["function_body"](c, "bdl_program_body")
                assert entry["calls"](public) == entry["expected_producers"](
                    plan
                ) + [("bdl_program_body", "")]
                assert "uintptr_t stage = 0;" in body
                assert "uintptr_t stripe = 0;" in body
                assert (
                    c.count("bdl_config();") == 1 and "bdl_config(" not in body
                )
                assert "if (!m && !n)" not in body
                checked.append(
                    {
                        "k": k,
                        "m_blocks": m_blocks,
                        "n_stripes": n_stripes,
                        **shape,
                        "physical": physical,
                        "addresses": addresses,
                    }
                )
                if (m_blocks, n_stripes) == (3, 2):
                    sample = source
    # Existing negatives check physical B payload, first-reader inheritance,
    # all K steps, premature C/Store, DMA address and complete event lifetimes.
    negative = residency["check"](sample, opt=opt)
    tail_negative = tail["check"](sample, opt=opt)

    # The shape assertions must also reject a legal but slower first-K
    # ordering. Its per-Acc arithmetic is valid, so a verifier alone cannot
    # catch this scheduling regression.
    plan = verify(sample)
    first = [item for item in plan["program"] if item["op"] == "rvm.mma"]
    current = [item for item in first if item["lhs"] in (6, 7)][:8]
    assert [item["reg"] for item in current] == [8, 12, 9, 13, 10, 11, 14, 15]
    current[5]["reg"], current[6]["reg"] = current[6]["reg"], current[5]["reg"]
    try:
        suffix(plan)
    except AssertionError:
        pass
    else:
        raise AssertionError(
            "the old column suffix must fail the scheduling check"
        )

    forward_source = (inputs / "column-handoff.mlir").read_text()
    forward = schedule(inputs / "column-handoff.mlir")
    assert verify(forward) == verify(forward_source), "forward plan changed"
    assert emit(forward) == emit(forward_source), "forward generated C changed"
    # Lock the already accepted complete multi-panel kernels, including
    # their public entry and output drain. These are real K512/K1024 paths.
    hashes = {
        512: "1c27cbad1498349652bd83d9802358dd78126e24315c73a5a82c313194a23618",
        1024: "ad8b38e699da431e5a224ddc008d928555c9c1b65a457176554ed6e72812d96c",
    }
    for size, expected in hashes.items():
        source = schedule(
            inputs / "prologue-panel.mlir", m=size, n=size, k=size
        )
        plan = verify(source)
        assert plan["k"] == size and plan["panel_pipeline"] == "overlap"
        assert hashlib.sha256(emit(source).encode()).hexdigest() == expected
    return {
        "cases": checked,
        "residency_negatives": negative,
        "tail_negatives": tail_negative,
        "preserved": ["forward", "512x512x512", "1024x1024x1024"],
        "kernel_executed": False,
        "simulator_run": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--opt", type=Path, default=os.environ.get("BUDDY_OPT"))
    parser.add_argument("--driver", type=Path)
    parser.add_argument("--helpers", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    if args.opt is None:
        parser.error("--opt or BUDDY_OPT must identify buddy-opt")
    driver = args.driver or args.opt.with_name("buddy-bdl-schedule-test")
    print(
        json.dumps(check(args.inputs, args.opt, driver, args.helpers), indent=2)
    )


if __name__ == "__main__":
    main()
