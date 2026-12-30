# RUN: %PYTHON %s %S/Inputs/column-tail.mlir
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check per-Acc epilogue stores using low-level verification only."""

import argparse
import json
import os
import re
import runpy
import subprocess
import tempfile
from pathlib import Path

ISSUES = runpy.run_path(str(Path(__file__).with_name("column-handoff.py")))[
    "issues"
]


def check(ir, *, opt=None, reader=None):
    assert "bdl.program" in ir and "bdl.plan =" not in ir
    assert not any(op in ir for op in ("aref.", "kernel.contract", "linalg."))
    lines, ops = ir.splitlines(keepends=True), ISSUES(ir)
    tail = [item for item in ops if item.guard == 2]
    old = [item for item in ops if item.guard == -1]

    def run(source, *passes):
        if reader:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "input.mlir"
                path.write_text(source)
                return subprocess.run(
                    [str(reader), str(path)], capture_output=True, text=True
                )
        return subprocess.run(
            [str(opt), *passes], input=source, capture_output=True, text=True
        )

    positive = run(ir, "--bdl-verify", "--bdl-print-plan", "-o", os.devnull)
    assert positive.returncode == 0, positive.stderr
    plan = json.loads(positive.stdout if reader else positive.stderr)
    assert plan["retain_b"] and plan["k_order"] == "alternating"
    rows, cols = plan["tm"] // 16, plan["tn"] // 16
    epilogue = [item for item in tail if item.op.startswith("rvm.")]
    expected = [
        (op, 8 + row * cols + column)
        for column in range(cols)
        for op in ("rvm.mma", "rvm.store")
        for row in range(rows)
    ] + [("rvm.arrive", None)]
    assert [(item.op, item.fields.get("reg")) for item in epilogue] == expected
    # Each column's stores precede another column's independent final MMAs.
    assert epilogue[rows].op == "rvm.store"
    assert epilogue[2 * rows].op == "rvm.mma"
    if not reader:
        translated = subprocess.run(
            [str(Path(opt).with_name("buddy-translate")), "--bdl-to-c"],
            input=ir,
            capture_output=True,
            text=True,
        )
        assert translated.returncode == 0, translated.stderr
        assert "bdl_mstore(" in translated.stdout

    passed = []

    def reject(name, broken, *reasons):
        source = "".join(broken)
        assert source != ir, name
        result = run(source, "--bdl-verify", "-o", os.devnull)
        assert result.returncode != 0, name
        assert any(reason in result.stderr for reason in reasons), (
            name,
            result.stderr[:1400],
        )
        passed.append(name)

    def remove(item):
        broken = lines.copy()
        del broken[item.line]
        return broken

    def move_before(item, destination):
        assert destination < item.line
        broken = remove(item)
        broken.insert(destination, lines[item.line])
        return broken

    final_mma = next(item for item in tail if item.op == "rvm.mma")
    final_store = next(item for item in tail if item.op == "rvm.store")
    reject(
        "store before its final K update",
        move_before(final_store, final_mma.line),
        "Acc store before all K steps or duplicate store",
    )
    reject(
        "missing final K update",
        remove(final_mma),
        "Acc store before all K steps or duplicate store",
    )
    duplicate = lines.copy()
    duplicate.insert(final_mma.line, lines[final_mma.line])
    reject(
        "duplicate final K update",
        duplicate,
        "MMA violates Acc K order or operand lifetime",
    )
    duplicate = lines.copy()
    duplicate.insert(final_store.line, lines[final_store.line])
    reject(
        "duplicate final store",
        duplicate,
        "Acc store before all K steps or duplicate store",
        "wrong physical Acc generation",
    )
    broken = lines.copy()
    broken[final_store.line] = re.sub(
        r"addr = \d+",
        f"addr = {final_store.fields['addr'] + 64}",
        broken[final_store.line],
        count=1,
    )
    reject(
        "wrong final D address",
        broken,
        "Acc address does not match its output microtile",
    )

    seed = next(
        item
        for item in ops
        if item.op == "rvm.load" and item.fields.get("role") == "C"
    )
    previous = next(
        item
        for item in old
        if item.op == "rvm.store" and item.fields["reg"] == seed.fields["reg"]
    )
    reject(
        "C seed before preceding tile store",
        move_before(seed, previous.start),
        "Acc overwritten before preceding store",
    )

    bind = next(
        item
        for item in tail
        if item.op == "event.bind" and item.fields["id"] == 2
    )
    assert lines[bind.line + 1].strip() == "bdl.rvm.arrive <id = 2>"
    last_store = [item for item in tail if item.op == "rvm.store"][-1]
    broken = lines.copy()
    pair = broken[bind.line : bind.line + 2]
    del broken[bind.line : bind.line + 2]
    broken[last_store.line : last_store.line] = pair
    reject(
        "E2 before final matrix store",
        broken,
        "deferred drain before all matrix stores",
    )
    previous_ack = next(
        item
        for item in tail
        if item.op == "event.ack" and item.fields["id"] == 3
    )
    reject(
        "incomplete previous E3 confirmation",
        remove(previous_ack),
        "incomplete event handshake",
    )
    previous_group = [
        item
        for item in tail
        if item.line < final_mma.line and item.op.startswith("event.")
    ]
    assert len(previous_group) == 4
    excluded = {item.line for item in previous_group}
    reject(
        "missing previous E3 confirmation",
        [line for index, line in enumerate(lines) if index not in excluded],
        "missing previous E3 acknowledgement in epilogue",
    )
    final_dma_bind = next(
        item
        for item in tail
        if item.op == "event.bind" and item.fields["id"] == 3
    )
    assert "bdl.dma.store" in lines[final_dma_bind.line + 1]
    broken = lines.copy()
    pair = broken[final_dma_bind.line : final_dma_bind.line + 2]
    del broken[final_dma_bind.line : final_dma_bind.line + 2]
    broken[bind.line : bind.line] = pair
    reject(
        "final DMA before E2 drain confirmation",
        broken,
        "D DMA before RVM/RVV completion or duplicate writeback",
    )
    final_ack = [
        item
        for item in tail
        if item.op == "event.ack" and item.fields["id"] == 3
    ][-1]
    reject(
        "incomplete final E3 confirmation",
        remove(final_ack),
        "incomplete event handshake",
    )
    final_group = [
        item
        for item in tail
        if item.line > final_dma_bind.line + 1 and item.op.startswith("event.")
    ]
    assert len(final_group) == 4
    excluded = {item.line for item in final_group}
    reject(
        "missing final E3 confirmation",
        [line for index, line in enumerate(lines) if index not in excluded],
        "return before final DMA completion or event unbind",
    )
    return {
        "positive": 1 if reader else 2,
        "negative": len(passed),
        "checks": passed,
        "kernel_executed": False,
        "simulator_run": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--opt", type=Path, default=os.environ.get("BUDDY_OPT"))
    parser.add_argument("--reader", type=Path)
    args = parser.parse_args()
    if not args.opt and not args.reader:
        parser.error("--opt or BUDDY_OPT must identify buddy-opt")
    print(
        json.dumps(
            check(args.input.read_text(), opt=args.opt, reader=args.reader),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
