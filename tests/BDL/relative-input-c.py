# RUN: %PYTHON %s %S/Inputs/two-step-handoff.mlir
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check emitted C input addresses with arithmetic, without executing a kernel."""

import argparse
import json
import os
import re
import runpy
import subprocess
from collections import Counter
from pathlib import Path

ISSUES = runpy.run_path(str(Path(__file__).with_name("column-handoff.py")))[
    "issues"
]


def value(expression, variables):
    """Evaluate only the integer expression grammar emitted for input bases."""
    tokens = re.findall(r"\d+|[A-Za-z_]\w*|==|!=|[()+*?:&-]", expression)
    assert "".join(tokens) == re.sub(r"\s+", "", expression), expression
    position = 0

    def take(token):
        nonlocal position
        if position < len(tokens) and tokens[position] == token:
            position += 1
            return True
        return False

    def primary():
        nonlocal position
        if take("("):
            result = conditional()
            assert take(")"), expression
            return result
        token = tokens[position]
        position += 1
        return int(token) if token.isdigit() else variables[token]

    def product():
        result = primary()
        while take("*"):
            result *= primary()
        return result

    def addition():
        result = product()
        while position < len(tokens) and tokens[position] in ("+", "-"):
            plus = take("+")
            assert plus or take("-")
            operand = product()
            result = result + operand if plus else result - operand
        return result

    def equality():
        result = addition()
        while position < len(tokens) and tokens[position] in ("==", "!="):
            equal = take("==")
            assert equal or take("!=")
            operand = addition()
            result = int(result == operand if equal else result != operand)
        return result

    def bitwise():
        result = equality()
        while take("&"):
            result &= equality()
        return result

    def conditional():
        condition = bitwise()
        if not take("?"):
            return condition
        yes = conditional()
        assert take(":"), expression
        no = conditional()
        return yes if condition else no

    result = conditional()
    assert position == len(tokens), expression
    return result


def arguments(text):
    result, depth, start = [], 0, 0
    for index, character in enumerate(text):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif character == "," and not depth:
            result.append(text[start:index].strip())
            start = index + 1
    assert depth == 0, text
    return result + [text[start:].strip()]


def input_calls(c):
    """Retain lexical declarations for each actual HAL input address."""
    scopes, found = [[]], []
    for line in c.splitlines():
        if line.strip() == "}":
            scopes.pop()
            continue
        if line.endswith("{"):
            scopes.append([])
        declaration = re.search(r"const uintptr_t (\w+) = (.*);$", line)
        if declaration:
            scopes[-1].append(declaration.groups())
        call = re.search(r"\bbdl_(mload|dma)_([abc])\((.*)\);$", line)
        if call:
            kind, role, args = call.groups()
            found.append((kind, role.upper(), arguments(args), sum(scopes, [])))
    assert len(scopes) == 1, "unbalanced generated C scopes"
    return found


def prove_addresses(ir, plan, c):
    """Compare generated expressions to tensor ownership and resource slots."""
    operations = [
        item
        for item in ISSUES(ir)
        if item.op in ("rvm.load", "dma.load") and item.fields["role"] in "ABC"
    ]
    calls = input_calls(c)
    assert len(operations) == len(calls)
    slots = {
        (item["role"], item["slot"]): item["addr"]
        for item in plan["resources"]["spm"]
    }
    assert all((role, slot) in slots for role in "ABC" for slot in range(3))
    assert "uintptr_t stage = 0;" in c and "stage = next_stage;" in c
    assert "uintptr_t stripe = 0;" in c and "stripe = next_stripe;" in c
    assert plan["order"] == "nm" and plan["resident"]
    mt, nt = plan["m"] // plan["tm"], plan["n"] // plan["tn"]
    coverage = Counter()
    phases, previous_edges = set(), set()
    for item, (kind, role, args, declarations) in zip(operations, calls):
        assert role == item.fields["role"]
        assert kind == ("mload" if item.op == "rvm.load" else "dma")
        delta = item.guard if item.guard in (-1, 1) else 0
        for n in range(nt):
            for m in range(mt):
                ordinal = n * mt + m
                if item.guard == 0 and ordinal:
                    continue
                if item.guard == 2 and ordinal != mt * nt - 1:
                    continue
                owner = ordinal + delta
                if not 0 <= owner < mt * nt:
                    continue
                owner_n, owner_m = divmod(owner, mt)
                if item.fields.get("first") and owner_m:
                    continue
                variables = {
                    "m": m,
                    "n": n,
                    "stage": ordinal % 3,
                    "stripe": n % 3,
                }
                for name, expression in declarations:
                    variables[name] = value(expression, variables)
                if delta:
                    assert (variables["tile_m"], variables["tile_n"]) == (
                        owner_m,
                        owner_n,
                    )
                phase = (owner_n if role == "B" else owner) % 3
                expected = (
                    slots[role, phase] + item.fields["addr"] - slots[role, 0]
                )
                actual = value(args[1 if kind == "mload" else 2], variables)
                assert actual == expected, (
                    f"{item.op} {role}, delta {delta}, tile ({m}, {n}), "
                    f"owner ({owner_m}, {owner_n}), slot {phase}: "
                    f"got {actual}, expected {expected}"
                )
                if kind == "dma":
                    coordinates = [value(arg, variables) for arg in args[3:]]
                    assert coordinates == (
                        [owner_m, item.fields["panel"]]
                        if role == "A"
                        else [owner_n, item.fields["panel"]]
                        if role == "B"
                        else [owner_m, owner_n]
                    )
                coverage[role, delta] += 1
                phases.add((role, delta, phase))
                if role == "B" and delta == -1:
                    previous_edges.add((n % 3, owner_n % 3, m == 0))
    assert set(coverage) == {
        ("A", 0),
        ("A", 1),
        ("B", -1),
        ("B", 0),
        ("B", 1),
        ("C", 0),
        ("C", 1),
    }
    assert all(
        (role, delta, phase) in phases
        for role, delta in coverage
        for phase in range(3)
    )
    # Both a previous tile in the same stripe and every previous-stripe
    # rotation, including stripe zero -> stripe two, must be observable.
    assert all((phase, phase, False) in previous_edges for phase in range(3))
    assert {(1, 0, True), (2, 1, True), (0, 2, True)} <= previous_edges
    return sum(coverage.values())


def check_previous_selector(source):
    """Check the currently unused nonresident t-1 selector at source level.

    Legal two-step streams carry A across the backedge and only load resident
    B under t-1. This complementary check covers the emitter's generic
    nonresident expression without fabricating an invalid issue stream.
    """
    assignment = re.search(
        r'if \(relativeDirection < 0\)\s+stage = "([^"]+)";', source
    )
    assert assignment, "missing negative-direction nonresident selector"
    expression = assignment[1]
    for stage in range(3):
        assert value(expression, {"stage": stage}) == (stage - 1) % 3


def check(ir, *, opt, source_root):
    counts, translations = [], []
    for m, n in ((128, 256), (160, 320)):
        # Four/five inner tiles decouple stage from the inner coordinate.
        # Four/five outer stripes force the resident rotation through zero.
        source = re.sub(r"\bm = \d+ : i64", f"m = {m} : i64", ir, count=1)
        source = re.sub(r"\bn = \d+ : i64", f"n = {n} : i64", source, count=1)
        checked = subprocess.run(
            [str(opt), "--bdl-verify", "--bdl-print-plan", "-o", os.devnull],
            input=source,
            capture_output=True,
            text=True,
            check=True,
        )
        plan = json.loads(checked.stderr)
        c = subprocess.check_output(
            [str(opt.with_name("buddy-translate")), "--bdl-to-c"],
            input=source,
            text=True,
        )
        counts.append(prove_addresses(source, plan, c))
        translations.append((source, plan, c))

    # Prove that the checker rejects the exact next-stripe regression.
    source, plan, c = translations[0]
    previous = "(wrap ? (stripe == 0 ? 2 : stripe - 1) : stripe)"
    assert previous in c
    broken = c.replace(previous, "(wrap ? next_stripe : stripe)")
    try:
        prove_addresses(source, plan, broken)
    except AssertionError as error:
        assert "delta -1" in str(error), str(error)
    else:
        raise AssertionError("accepted the original previous-stripe regression")
    check_previous_selector(
        (source_root / "midend/lib/Target/BDL/BDLToC.cpp").read_text()
    )
    return {
        "emitted_c_address_checks": counts,
        "previous_stripe_mutation_rejected": True,
        "nonresident_previous_source_expression_checked": True,
        "kernel_executed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--opt", type=Path, default=os.environ.get("BUDDY_OPT"))
    parser.add_argument(
        "--source-root",
        type=Path,
        default=os.environ.get(
            "BUDDY_SRC_ROOT", Path(__file__).resolve().parents[2]
        ),
    )
    args = parser.parse_args()
    if args.opt is None:
        parser.error("--opt or BUDDY_OPT must identify buddy-opt")
    print(
        json.dumps(
            check(
                args.input.read_text(),
                opt=args.opt,
                source_root=args.source_root,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
