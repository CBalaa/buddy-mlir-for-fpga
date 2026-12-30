# RUN: %PYTHON %s %S/Inputs/column-handoff.mlir --require-column-stores
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check a supplied low-level BDL handoff without invoking ARef or simulation."""

import argparse
import json
import os
import re
import subprocess
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Issue:
    line: int
    op: str
    fields: dict
    guard: int | None
    start: int | None


def issues(ir):
    """Read the printed low-level operations while retaining tile ownership."""
    guard = start = None
    found = []
    for index, line in enumerate(ir.splitlines(keepends=True)):
        match = re.match(r"\s*bdl\.([\w.]+)(?:\s*<(.*)>)?\s*$", line)
        if not match:
            continue
        op, attrs = match.groups()
        fields = {}
        for key, string, integer, boolean in re.findall(
            r'(\w+) = (?:(?:"([^"\n]*)")|(-?\d+)|(true|false))', attrs or ""
        ):
            fields[key] = (
                string
                if string
                else int(integer)
                if integer
                else boolean == "true"
            )
        if op == "tile.begin":
            assert guard is None, "nested tile guard in fixture"
            guard, start = fields["delta"], index
        found.append(Issue(index, op, fields, guard, start))
        if op == "tile.end":
            assert guard is not None, "unmatched tile guard in fixture"
            guard = start = None
    assert guard is None and found, "missing or incomplete BDL issues"
    return found


def prove_lifetimes(plan):
    """Check static def-use intervals, with no values, timing or device model."""
    rows, cols, steps = plan["tm"] // 16, plan["tn"] // 16, plan["tk"] // 32
    tiles = (plan["m"] // plan["tm"]) * (plan["n"] // plan["tn"])
    slots = {
        item["role"]: item["addr"]
        for item in plan["resources"]["spm"]
        if item["slot"] == 0
    }
    nodes = []
    guard = None
    for tile in range(tiles):
        for item in plan["program"]:
            op = item["op"]
            if op == "tile.begin":
                assert guard is None
                guard = item["delta"]
                continue
            if op == "tile.end":
                guard = None
                continue
            assert not op.startswith("repeat."), "expected unrolled K issues"
            if (guard == 0 and tile != 0) or (guard == 2 and tile != tiles - 1):
                continue
            owner = tile + guard if guard in (-2, -1, 1) else tile
            if not 0 <= owner < tiles:
                continue
            if op.startswith("rvm."):
                nodes.append((owner, item))

    loads = defaultdict(list)
    seeds, stores, updates = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
    )
    for position, (owner, item) in enumerate(nodes):
        op, reg, role = item["op"], item["reg"], item["role"]
        if op == "rvm.load":
            if role == "C":
                seeds[owner, reg].append(position)
            else:
                offset = item["addr"] - slots[role]
                index, step = (
                    offset // plan["tk"] // 16,
                    offset % plan["tk"] // 32,
                )
                loads[reg].append((position, owner, role, index, step))
        elif op == "rvm.store":
            stores[owner, reg].append(position)
        elif op == "rvm.mma":
            updates[owner, reg].append(position)

    readers = defaultdict(list)
    for tile in range(tiles):
        for reg in range(8, 8 + rows * cols):
            assert len(seeds[tile, reg]) == len(stores[tile, reg]) == 1
            seed, store = seeds[tile, reg][0], stores[tile, reg][0]
            multiplies = updates[tile, reg]
            assert len(multiplies) == steps
            for step, position in enumerate(multiplies):
                assert seed < position < store
                item = nodes[position][1]
                for field, role, index in (
                    ("lhs", "A", (reg - 8) // cols),
                    ("rhs", "B", (reg - 8) % cols),
                ):
                    definitions = loads[item[field]]
                    before = (
                        bisect_right(
                            [definition[0] for definition in definitions],
                            position,
                        )
                        - 1
                    )
                    assert before >= 0, "MMA operand lacks a definition"
                    definition = definitions[before]
                    assert definition[1:] == (tile, role, index, step), (
                        tile,
                        reg,
                        step,
                        definition,
                    )
                    readers[definition[0]].append(position)
            if tile:
                assert stores[tile - 1, reg][0] < seed
    for definitions in loads.values():
        for index, definition in enumerate(definitions):
            position, owner, role, _, _ = definition
            uses = readers[position]
            assert len(uses) == (cols if role == "A" else rows)
            assert all(nodes[use][0] == owner for use in uses)
            if index + 1 < len(definitions):
                assert max(uses) < definitions[index + 1][0]
    return {
        "tiles": tiles,
        "accumulator_chains": tiles * rows * cols,
        "matrix_definitions": sum(map(len, loads.values())),
        "ordered_k_updates": sum(map(len, updates.values())),
    }


def check(ir, *, opt=None, require_column_stores=False):
    """Verify the fixture, translate it, then reject independent hazards."""
    opt = Path(opt or os.environ["BUDDY_OPT"])
    assert "bdl.program" in ir and "bdl.plan =" not in ir
    assert not any(
        op in ir for op in ("aref.", "kernel.contract", "linalg.")
    ), "test input must already be low-level BDL"

    def run(source, *passes, tool=opt):
        return subprocess.run(
            [str(tool), *passes],
            input=source,
            text=True,
            capture_output=True,
        )

    positive = run(ir, "--bdl-verify", "--bdl-print-plan", "-o", os.devnull)
    assert positive.returncode == 0, positive.stderr
    plan = json.loads(positive.stderr)
    assert plan["gemm_schedule"] == "auto"
    assert plan["input_stages"] == 3 and plan["input_events"] == "merged"
    assert plan["banks"] == "colored" and plan["last_use"]
    assert plan["defer_drain"] and plan["resident"]
    assert plan["resources"]["m_registers"] <= 8
    assert plan["resources"]["acc_registers"] <= 8
    assert plan["k"] == plan["tk"]
    assert plan["m"] // plan["tm"] >= 3
    assert plan["n"] // plan["tn"] >= 2
    assert plan["stats"]["mma"] == plan["m"] * plan["n"] * plan["k"] // 8192
    lifetimes = prove_lifetimes(plan)
    translated = run(ir, "--bdl-to-c", tool=opt.with_name("buddy-translate"))
    assert translated.returncode == 0, translated.stderr
    for name in ("bdl_mload_c(", "bdl_mload_b(", "bdl_mma(", "bdl_mstore("):
        assert name in translated.stdout, name

    lines = ir.splitlines(keepends=True)
    ops = issues(ir)
    old = [item for item in ops if item.guard == -1]
    first_old = next(item for item in old if item.op == "rvm.mma")
    seed = next(
        item
        for item in ops
        if item.op == "rvm.load" and item.fields["role"] == "C"
    )
    operand = next(
        item
        for item in ops
        if item.op == "rvm.load"
        and item.fields["role"] == "B"
        and item.guard is None
    )
    old_stores = [item for item in old if item.op == "rvm.store"]
    cols, rows = plan["tn"] // 16, plan["tm"] // 16
    if require_column_stores:
        assert [item.fields["reg"] for item in old_stores] == [
            8 + row * cols + column
            for column in range(cols)
            for row in range(rows)
        ]

    passed = []

    def reject(name, broken, *reasons):
        source = "".join(broken) if isinstance(broken, list) else broken
        assert source != ir, name
        result = run(source, "--bdl-verify", "-o", os.devnull)
        assert result.returncode == 1, (name, result.returncode, result.stderr)
        assert any(reason in result.stderr for reason in reasons), (
            name,
            reasons,
            result.stderr[:1000],
        )
        passed.append(name)

    def move_before(item, destination):
        assert destination < item.line
        broken = lines.copy()
        del broken[item.line]
        broken.insert(destination, lines[item.line])
        return broken

    reject(
        "C overwrites the preceding tile's accumulator",
        move_before(seed, first_old.start),
        "Acc overwritten before preceding store",
    )
    reject(
        "B overwrites the preceding tile's live matrix register",
        move_before(operand, first_old.start),
        "physical M register overwritten with outstanding readers",
    )
    a_load = next(
        item
        for item in ops
        if item.op == "rvm.load" and item.fields["role"] == "A"
    )
    reject(
        "A reloaded with live readers",
        lines[: a_load.line] + [lines[a_load.line]] + lines[a_load.line :],
        "M register overwritten with live MMA readers",
        "physical M register overwritten with outstanding readers",
    )
    # Keep the D address consistent with its Acc, while selecting an
    # accumulator whose final K update has yet to issue.
    first_store = old_stores[0]
    completed = {
        item.fields["reg"]
        for item in old
        if item.op == "rvm.mma" and item.line < first_store.line
    }
    incomplete = next(
        reg for reg in range(8, 8 + rows * cols) if reg not in completed
    )
    old_index, new_index = first_store.fields["reg"] - 8, incomplete - 8

    def offset(index):
        return 4 * (index // cols * 16 * plan["tn"] + index % cols * 16)

    address = first_store.fields["addr"] + offset(new_index) - offset(old_index)
    broken = lines.copy()
    broken[first_store.line] = re.sub(
        r"reg = \d+", f"reg = {incomplete}", broken[first_store.line], count=1
    )
    broken[first_store.line] = re.sub(
        r"addr = \d+", f"addr = {address}", broken[first_store.line], count=1
    )
    reject(
        "D stored before the accumulator's final K update",
        broken,
        "Acc store before all K steps or duplicate store",
    )
    reject(
        "missing C seed",
        lines[: seed.line] + lines[seed.line + 1 :],
        "missing leading C seed",
        "MMA violates Acc K order or operand lifetime",
        "compute before inputs",
        "wrong physical Acc generation",
    )
    reject(
        "duplicate C seed",
        lines[: seed.line] + [lines[seed.line]] + lines[seed.line :],
        "Acc seed before C completion or duplicate seed",
        "Acc overwritten before preceding store",
    )

    body_mma = next(
        item
        for item in reversed(ops)
        if item.op == "rvm.mma" and item.guard is None
    )
    reject(
        "missing K update",
        lines[: body_mma.line] + lines[body_mma.line + 1 :],
        "MMA violates Acc K order or operand lifetime",
        "physical M register overwritten with outstanding readers",
        "missing next operand load after last MMA reader",
        "M register overwritten with live MMA readers",
        "incomplete independent tile",
    )

    broken = lines.copy()
    broken[operand.line], count = re.subn(
        r"addr = \d+",
        f"addr = {operand.fields['addr'] + 32}",
        broken[operand.line],
        count=1,
    )
    assert count == 1
    reject(
        "B loaded from the wrong K step",
        broken,
        "MMA role, K step or destination mismatch",
        "duplicate RVM input load",
    )

    # Preserve the old-tile guard when publishing E2 before its stores.
    bind = next(
        item
        for item in old
        if item.op == "event.bind" and item.fields["id"] == 2
    )
    arrive = next(
        item
        for item in old
        if item.op == "rvm.arrive" and item.fields["id"] == 2
    )
    assert arrive.line == bind.line + 1
    broken = lines.copy()
    end = next(
        item
        for item in old
        if item.op == "tile.end" and item.start == bind.start
    )
    if bind.line == bind.start + 1 and end.line == arrive.line + 1:
        del broken[bind.start : end.line + 1]
    else:
        del broken[bind.line : arrive.line + 1]
    broken[first_old.start : first_old.start] = [
        "    bdl.tile.begin <delta = -1>\n",
        lines[bind.line],
        lines[arrive.line],
        "    bdl.tile.end\n",
    ]
    reject(
        "E2 published before all old stores",
        broken,
        "deferred drain before all matrix stores",
        "E2 arrival disagrees with acc_handoff",
        "E2 arrival before all handoff stores",
    )

    ack = next(
        item
        for item in ops
        if item.op == "event.ack" and item.fields["id"] == 0
    )
    reject(
        "interrupted input event handshake",
        lines[: ack.line] + lines[ack.line + 1 :],
        "incomplete event handshake",
    )
    wait = next(
        item
        for item in ops
        if item.op == "event.wait" and item.fields["id"] == 0
    )
    broken = lines.copy()
    broken[wait.line], count = re.subn(
        r"count = \d+", "count = 1", broken[wait.line], count=1
    )
    assert count == 1
    reject("incorrect input arrival count", broken, "incorrect event arrival")
    return {
        "positive": 3,
        "lifetimes": lifetimes,
        "negative": len(passed),
        "checks": passed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="an already lowered BDL program"
    )
    parser.add_argument("--opt", type=Path, default=os.environ.get("BUDDY_OPT"))
    parser.add_argument("--require-column-stores", action="store_true")
    args = parser.parse_args()
    if args.opt is None:
        parser.error("--opt or BUDDY_OPT must identify buddy-opt")
    print(
        json.dumps(
            check(
                args.input.read_text(),
                opt=args.opt,
                require_column_stores=args.require_column_stores,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
