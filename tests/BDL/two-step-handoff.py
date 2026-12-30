# RUN: %PYTHON %s %S/Inputs/two-step-handoff.mlir
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check both deferred K slices using low-level verification and def-use proofs."""

import argparse
import json
import os
import re
import runpy
import subprocess
from pathlib import Path

COMMON = runpy.run_path(str(Path(__file__).with_name("column-handoff.py")))


def check(ir, *, opt=None):
    opt = Path(opt or os.environ["BUDDY_OPT"])
    common = COMMON["check"](ir, opt=opt, require_column_stores=True)
    lines, ops = ir.splitlines(keepends=True), COMMON["issues"](ir)
    header = lines[
        next(i for i, line in enumerate(lines) if "bdl.program" in line)
    ]
    tk = int(re.search(r"\btk = (\d+) : i64", header)[1])
    tn = int(re.search(r"\btn = (\d+) : i64", header)[1])
    tm = int(re.search(r"\btm = (\d+) : i64", header)[1])
    rows, cols, steps = tm // 16, tn // 16, tk // 32
    pen, last = steps - 2, steps - 1
    assert steps >= 4 and rows == 2 and cols == 4
    assert "handoff_steps = 2 : i64" in header
    current = [item for item in ops if item.guard is None]
    old = [item for item in ops if item.guard == -1]
    tail = [item for item in ops if item.guard == 2]
    # Both penultimate and final K contributions must be present in each
    # guarded suffix, with every accumulator appearing exactly twice.
    for suffix in (old, tail):
        for reg in range(8, 8 + rows * cols):
            assert (
                sum(
                    item.op == "rvm.mma" and item.fields["reg"] == reg
                    for item in suffix
                )
                == 2
            )

    first_mma = next(item for item in old if item.op == "rvm.mma")
    first_new_mma = next(item for item in current if item.op == "rvm.mma")
    current_loads = [item for item in current if item.op == "rvm.load"]
    bases = {
        role: next(
            item.fields["addr"]
            for item in current_loads
            if item.fields["role"] == role
        )
        for role in ("A", "B")
    }

    def step(item):
        return (item.fields["addr"] - bases[item.fields["role"]]) % tk // 32

    def find_load(source, role, k):
        return next(
            item
            for item in source
            if item.op == "rvm.load"
            and item.fields["role"] == role
            and step(item) == k
        )

    passed = []

    def reject(name, broken, *reasons):
        source = "".join(broken)
        assert source != ir, name
        result = subprocess.run(
            [str(opt), "--bdl-verify", "-o", os.devnull],
            input=source,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 1 and any(
            reason in result.stderr for reason in reasons
        ), (name, reasons, result.stderr[:1200])
        passed.append(name)

    def remove(item):
        """Remove a command and an otherwise empty enclosing tile guard."""
        broken = lines.copy()
        if item.guard is not None:
            end = next(
                issue
                for issue in ops
                if issue.op == "tile.end" and issue.start == item.start
            )
            if item.line == item.start + 1 and end.line == item.line + 1:
                del broken[item.start : end.line + 1]
                return broken
        del broken[item.line]
        return broken

    def earlier(item, destination):
        assert destination < item.line
        broken = remove(item)
        broken.insert(destination, lines[item.line])
        return broken

    live_m = (
        "M register overwritten with live MMA readers",
        "physical M register overwritten with outstanding readers",
    )
    old_b = find_load(old, "B", last)
    reject(
        "last B overwrites the penultimate slice before its readers",
        earlier(old_b, first_mma.line),
        *live_m,
    )
    pen_b = find_load(current, "B", pen)
    reject(
        "penultimate B overwrites an earlier current slice",
        earlier(pen_b, first_new_mma.line),
        *live_m,
    )
    for k, name in ((pen, "penultimate A"), (last, "final A")):
        load = find_load(current, "A", k)
        previous = next(
            item
            for item in reversed(current_loads)
            if item.line < load.line
            and item.fields["role"] == "A"
            and item.fields["reg"] == load.fields["reg"]
        )
        reader = next(
            item
            for item in current
            if previous.line < item.line < load.line
            and item.op == "rvm.mma"
            and item.fields["lhs"] == load.fields["reg"]
        )
        reject(
            f"{name} overwrites a live A group",
            earlier(load, reader.line),
            *live_m,
        )
        reject(
            f"missing {name} at the backedge",
            remove(load),
            "missing deferred A operand at handoff backedge",
            "incomplete independent tile or interrupted handshake",
        )
    reject(
        "missing penultimate B at the backedge",
        remove(pen_b),
        "missing deferred B operand at handoff backedge",
        "incomplete independent tile or interrupted handshake",
    )
    for k, name in ((pen, "penultimate"), (last, "final")):
        lhs = ((k + 1) % 2) * (rows + cols)
        mma = next(
            item
            for item in old
            if item.op == "rvm.mma"
            and item.fields["reg"] == 8
            and item.fields["lhs"] == lhs
        )
        reject(
            f"missing old {name} K update",
            remove(mma),
            *live_m,
            "Acc store before all K steps or duplicate store",
            "MMA violates Acc K order or operand lifetime",
        )
    final_b = find_load(tail, "B", last)
    reject(
        "missing final B in the epilogue",
        remove(final_b),
        "MMA role, K step or destination mismatch",
        "wrong physical M register generation",
    )
    for value in (0, 3):
        reject(
            f"invalid handoff_steps {value}",
            ir.replace(
                "handoff_steps = 2 : i64", f"handoff_steps = {value} : i64", 1
            ).splitlines(keepends=True),
            "malformed BDL program",
        )
    reject(
        "two-step stream cannot silently use the default one-step protocol",
        ir.replace("handoff_steps = 2 : i64, ", "", 1).splitlines(
            keepends=True
        ),
        "RVM load violates register group or row assignment",
    )
    reject(
        "two-step protocol without accumulator handoff",
        re.sub(r"acc_handoff = \d+", "acc_handoff = 0", ir, count=1).splitlines(
            keepends=True
        ),
        "malformed BDL program",
    )
    body = rows * cols * (steps - 2)
    reject(
        "two-step transfer point exceeds the reduced body",
        re.sub(
            r"drain_at = \d+", f"drain_at = {body + 1}", ir, count=1
        ).splitlines(keepends=True),
        "malformed BDL program",
    )
    # A recorded issue stream without the new metadata must retain its
    # original interpretation. Making that default explicit preserves C.
    legacy = (
        Path(__file__)
        .with_name("Inputs")
        .joinpath("column-handoff.mlir")
        .read_text()
    )
    assert "handoff_steps" not in legacy
    explicit = legacy.replace(
        "bdl.program {", "bdl.program {handoff_steps = 1 : i64, ", 1
    )
    translations = []
    for source in (legacy, explicit):
        subprocess.run(
            [str(opt), "--bdl-verify", "-o", os.devnull],
            input=source,
            text=True,
            check=True,
            capture_output=True,
        )
        translations.append(
            subprocess.check_output(
                [str(opt.with_name("buddy-translate")), "--bdl-to-c"],
                input=source,
                text=True,
            )
        )
    assert translations[0] == translations[1]
    return {
        "common": common,
        "two_step_negative": len(passed),
        "legacy_default_matches_explicit_one": True,
        "checks": passed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--opt", type=Path, default=os.environ.get("BUDDY_OPT"))
    args = parser.parse_args()
    if args.opt is None:
        parser.error("--opt or BUDDY_OPT must identify buddy-opt")
    print(json.dumps(check(args.input.read_text(), opt=args.opt), indent=2))


if __name__ == "__main__":
    main()
