# RUN: %PYTHON %s %S/Inputs/k-residency.mlir
# RUN: %PYTHON %s %S/Inputs/k-residency-min-k.mlir
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check alternating K, retained B payloads and emitted C with static proofs.

Use only explicit low-level BDL, the production verifier and C translator.
No numerical tensors, execution queues, device or cycle model is involved.
"""

import argparse
import json
import os
import re
import runpy
import subprocess
from collections import Counter
from pathlib import Path

COMMON = runpy.run_path(str(Path(__file__).with_name("column-handoff.py")))


def prove_physical_operands(plan):
    """Extend the logical def-use proof with the actual retained M payload.

    The common proof requires every logical A/B definition, including a
    retained request, to have exactly its complete reader set before reuse.
    Each per-Acc chain visits all logical K32 ordinals exactly once. Mapping
    both operands through a bijection then visits every physical K32 once.
    """
    logical = COMMON["prove_lifetimes"](plan)
    mt, nt = plan["m"] // plan["tm"], plan["n"] // plan["tn"]
    km, tk = plan["target"]["mma_k"], plan["tk"]
    steps = tk // km
    assert plan["k_order"] == "alternating" and plan["retain_b"]
    assert plan.get("handoff_steps", 1) == 1
    assert mt >= 2 and plan["k"] == tk
    slots = {
        item["role"]: item["addr"]
        for item in plan["resources"]["spm"]
        if item["slot"] == 0
    }
    actual, loads, inherited = {}, Counter(), 0
    covered_directions, stripe_heads = set(), set()
    for tile in range(mt * nt):
        stripe, inner = divmod(tile, mt)
        sequence = [steps - 1 - k if inner & 1 else k for k in range(steps)]
        assert sorted(sequence) == list(range(steps))
        # This is the exact XOR expression selected by the C emitter for
        # supported power-of-two K extents. Microtile offsets stay unchanged.
        for ordinal, physical in enumerate(sequence):
            mask = tk - km if inner & 1 else 0
            assert ordinal * km ^ mask == physical * km
        covered_directions.add(inner & 1)
        if not inner:
            assert sequence[0] == 0
            stripe_heads.add(stripe % 3)
        guard = None
        for item in plan["program"]:
            op = item["op"]
            if op == "tile.begin":
                assert guard is None
                guard = item["delta"]
                continue
            if op == "tile.end":
                guard = None
                continue
            if op != "rvm.load" or item["role"] not in "AB":
                continue
            if (guard == 0 and tile) or (guard == 2 and tile != mt * nt - 1):
                continue
            owner = tile + guard if guard in (-1, 1) else tile
            if not 0 <= owner < mt * nt:
                continue
            role, reg = item["role"], item["reg"]
            owner_stripe, owner_inner = divmod(owner, mt)
            width = plan["target"]["mma_m" if role == "A" else "mma_n"]
            offset = item["addr"] - slots[role]
            index, ordinal = offset // tk // width, offset % tk // km
            physical = steps - 1 - ordinal if owner_inner & 1 else ordinal
            payload = (
                role,
                owner if role == "A" else owner_stripe,
                index,
                physical,
            )
            marker = bool(item.get("first"))
            assert marker == (role == "B" and ordinal == 0)
            if marker and owner_inner:
                assert reg in actual, (
                    "inheritance without a physical definition"
                )
                predecessor, bits = actual[reg]
                assert predecessor == owner - 1
                assert predecessor // mt == owner_stripe, (
                    "cross-stripe inheritance"
                )
                assert bits == payload, "inherited B has a different payload"
                inherited += 1
            else:
                actual[reg] = owner, payload
                loads[role] += 1
    cols = plan["tn"] // plan["target"]["mma_n"]
    assert inherited == nt * (mt - 1) * cols
    expected_b = mt * nt * cols * steps - inherited
    assert loads["B"] == expected_b == plan["stats"]["matrix_load_b"]
    assert covered_directions == {0, 1}
    if nt >= 4:
        assert stripe_heads == {0, 1, 2}
    return {
        "logical_lifetimes": logical,
        "actual_b_loads": loads["B"],
        "inherited_b_requests": inherited,
    }


def value(expression, variables):
    tokens = re.findall(r"\d+|[A-Za-z_]\w*|==|!=|[()+*?:&^-]", expression)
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
            assert take(")")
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

    def bitwise_and():
        result = equality()
        while take("&"):
            result &= equality()
        return result

    def bitwise_xor():
        result = bitwise_and()
        while take("^"):
            result ^= bitwise_and()
        return result

    def conditional():
        condition = bitwise_xor()
        if not take("?"):
            return condition
        yes = conditional()
        assert take(":")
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
    assert depth == 0
    return result + [text[start:].strip()]


def input_calls(c):
    scopes, directions, kinds, found = [[]], [None], [None], []
    for line in c.splitlines():
        stripped = line.strip()
        if stripped == "}":
            scopes.pop()
            directions.pop()
            kinds.pop()
            continue
        if stripped == "} else {":
            scopes.pop()
            direction, kind = directions.pop(), kinds.pop()
            scopes.append([])
            directions.append(1 if kind == "direction" else direction)
            kinds.append(kind)
        elif line.endswith("{"):
            scopes.append([])
            direction = line == "      if (!(m & 1)) {"
            directions.append(0 if direction else directions[-1])
            kinds.append("direction" if direction else None)
        declaration = re.search(r"const uintptr_t (\w+) = (.*);$", line)
        if declaration:
            scopes[-1].append(declaration.groups())
        call = re.search(r"\bbdl_mload_([abc])(_k)?\((.*)\);$", line)
        if call:
            role, xor_k, text = call.groups()
            args = arguments(text)
            if xor_k:
                assert role in "ab" and len(args) == 5
                reg, base, mask, offset, stride = args
                assert 0 <= int(offset) <= 2047
                args = [reg, f"{base} + ({offset} ^ {mask})", stride]
            prefix = line[: call.start()].strip()
            predicate = re.fullmatch(r"if \((.*)\)", prefix) if prefix else None
            assert not prefix or predicate, prefix
            found.append(
                (
                    role.upper(),
                    args,
                    sum(scopes, []),
                    predicate[1] if predicate else None,
                    directions[-1],
                )
            )
    assert len(scopes) == 1
    return found


def prove_c(plan, c):
    operations, guard = [], None
    for item in plan["program"]:
        if item["op"] == "tile.begin":
            assert guard is None
            guard = item["delta"]
        elif item["op"] == "tile.end":
            guard = None
        elif item["op"] == "rvm.load" and item["role"] in "ABC":
            operations.append((item, guard))
    calls = input_calls(c)
    specialized = "k_flip" not in c and plan.get("k_order") == "alternating"
    if specialized:
        assert c.count("      if (!(m & 1)) {") == 1, (
            "expected M direction predicate"
        )
        assert [call[-1] for call in calls] == [0] * len(operations) + [
            1
        ] * len(operations), "expected both complete direction bodies"
    else:
        assert all(call[-1] is None for call in calls)
    assert len(operations) * (2 if specialized else 1) == len(calls)
    mt, nt = plan["m"] // plan["tm"], plan["n"] // plan["tn"]
    assert f"for (uintptr_t m = 0; m < {mt}; ++m)" in c
    assert f"for (uintptr_t n = 0; n < {nt}; ++n)" in c
    assert "uintptr_t stage = 0;" in c and "stage = next_stage;" in c
    assert "uintptr_t stripe = 0;" in c and "stripe = next_stripe;" in c
    km, tk = plan["target"]["mma_k"], plan["tk"]
    order, retain = plan.get("k_order", "forward"), plan.get("retain_b", False)
    slots = {
        (item["role"], item["slot"]): item["addr"]
        for item in plan["resources"]["spm"]
    }
    checked, skipped = Counter(), Counter()
    for (item, guard), (role, args, declarations, predicate, direction) in zip(
        operations * (2 if specialized else 1), calls
    ):
        assert role == item["role"]
        delta = guard if guard in (-1, 1) else 0
        for n in range(nt):
            for m in range(mt):
                if direction is not None and m & 1 != direction:
                    continue
                ordinal = n * mt + m
                owner = ordinal + delta
                if not 0 <= owner < mt * nt:
                    continue
                if (guard == 0 and ordinal) or (
                    guard == 2 and ordinal != mt * nt - 1
                ):
                    continue
                owner_n, owner_m = divmod(owner, mt)
                env = {"m": m, "n": n, "stage": ordinal % 3, "stripe": n % 3}
                for name, expression in declarations:
                    env[name] = value(expression, env)
                if delta:
                    assert (env["tile_m"], env["tile_n"]) == (owner_m, owner_n)
                conditional = retain and role == "B" and bool(item.get("first"))
                assert bool(predicate) == conditional, (
                    "missing or extra physical-load predicate"
                )
                if conditional:
                    should_issue = owner_m == 0
                    assert bool(value(predicate, env)) == should_issue, (
                        "wrong first-B inheritance predicate"
                    )
                    if not should_issue:
                        skipped[role] += 1
                        continue
                offset = item["addr"] - slots[role, 0]
                if (
                    role in ("A", "B")
                    and order == "alternating"
                    and owner_m & 1
                ):
                    logical_k = offset % tk
                    offset += tk - km - 2 * logical_k
                slot = (owner_n if role == "B" else owner) % 3
                expected = slots[role, slot] + offset
                actual = value(args[1], env)
                assert actual == expected, (
                    f"{role} owner({owner_m},{owner_n}) delta{delta}: got{actual}, expected{expected}"
                )
                checked[role] += 1
    if retain:
        cols = plan["tn"] // plan["target"]["mma_n"]
        assert skipped["B"] == nt * (mt - 1) * cols
    return {
        "actual_load_addresses_checked": dict(checked),
        "inherited_b_calls_skipped": skipped["B"],
    }


def check(ir, *, opt):
    """Use production low-level entry points, never high-level scheduling."""
    # Reuse the existing protocol negatives on the forward encoding. The
    # retained stream has an earlier, more specific diagnostic when a
    # corrupted first-B address ceases to be ordinal zero.
    forward = re.sub(r'k_order = "alternating", ', "", ir, count=1)
    forward = re.sub(r"retain_b = true, ", "", forward, count=1)
    forward = re.sub(
        r"(bdl\.rvm\.load <[^\n>]*)\, first = true", r"\1", forward
    )
    common = COMMON["check"](forward, opt=opt, require_column_stores=True)

    def verify(source):
        result = subprocess.run(
            [str(opt), "--bdl-verify", "--bdl-print-plan", "-o", os.devnull],
            input=source,
            text=True,
            capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stderr)

    def translate(source):
        return subprocess.check_output(
            [str(opt.with_name("buddy-translate")), "--bdl-to-c"],
            input=source,
            text=True,
        )

    plan = verify(ir)
    explicit_forward = forward.replace(
        "bdl.program {",
        'bdl.program {k_order = "forward", retain_b = false, ',
        1,
    )
    verify(explicit_forward)
    assert translate(forward) == translate(explicit_forward)
    tm, tn = plan["tm"], plan["tn"]
    proofs = []
    for inner in (2, 3, 4, 5):
        source = re.sub(
            r"\bm = \d+ : i64", f"m = {inner * tm} : i64", ir, count=1
        )
        source = re.sub(
            r"\bn = \d+ : i64", f"n = {4 * tn} : i64", source, count=1
        )
        candidate = verify(source)
        c = translate(source)
        proofs.append(
            {
                "inner_tiles": inner,
                "physical_operands": prove_physical_operands(candidate),
                "c_addresses": prove_c(candidate, c),
            }
        )
        if inner == 3:
            mutation_plan, mutation_c = candidate, c

    lines, ops = ir.splitlines(keepends=True), COMMON["issues"](ir)
    first_b = next(
        item
        for item in ops
        if item.op == "rvm.load"
        and item.fields["role"] == "B"
        and item.fields.get("first")
    )
    other_b = next(
        item
        for item in ops
        if item.op == "rvm.load"
        and item.fields["role"] == "B"
        and not item.fields.get("first")
    )
    a = next(
        item
        for item in ops
        if item.op == "rvm.load" and item.fields["role"] == "A"
    )
    seed = next(
        item
        for item in ops
        if item.op == "rvm.load" and item.fields["role"] == "C"
    )
    passed = []

    def reject(name, source, *reasons):
        assert source != ir, name
        result = subprocess.run(
            [str(opt), "--bdl-verify", "-o", os.devnull],
            input=source,
            text=True,
            capture_output=True,
        )
        assert result.returncode == 1 and any(
            reason in result.stderr for reason in reasons
        ), (name, result.stderr[:1400])
        passed.append(name)

    def line_change(item, change):
        changed = lines.copy()
        changed[item.line] = change(changed[item.line])
        return "".join(changed)

    full_panel = "alternating K requires a full single-panel integer handoff"
    first_step = "retained B must explicitly mark exactly its first K load"
    invalid_role = "conditional RVM load requires retained first-step B"
    reject(
        "unknown K order",
        ir.replace('k_order = "alternating"', 'k_order = "unknown"', 1),
        "unknown K traversal",
    )
    reject(
        "forward cannot inherit B",
        ir.replace('k_order = "alternating"', 'k_order = "forward"', 1),
        "B register retention requires alternating K within a stripe",
    )
    reject(
        "missing order retains the forward default",
        re.sub(r'k_order = "alternating", ', "", ir, count=1),
        "B register retention requires alternating K within a stripe",
    )
    reject(
        "retention disabled with conditional loads",
        ir.replace("retain_b = true", "retain_b = false", 1),
        invalid_role,
    )
    reject(
        "one M block cannot inherit",
        re.sub(r"\bm = \d+ : i64", f"m = {tm} : i64", ir, count=1),
        "B register retention requires alternating K within a stripe",
    )
    reject(
        "partial K panel",
        re.sub(
            r"\bk = \d+ : i64",
            f"k = {plan['tk'] - plan['target']['mma_k']} : i64",
            ir,
            count=1,
        ),
        full_panel,
    )
    reject(
        "partial M tile",
        re.sub(r"\bm = \d+ : i64", f"m = {plan['m'] + 1} : i64", ir, count=1),
        full_panel,
    )
    reject(
        "partial N tile",
        re.sub(r"\bn = \d+ : i64", f"n = {plan['n'] + 1} : i64", ir, count=1),
        full_panel,
    )
    reject(
        "unsupported traversal order",
        ir.replace('order = "nm"', 'order = "mn"', 1),
        full_panel,
    )
    reject(
        "nonresident B",
        ir.replace("resident = true", "resident = false", 1),
        full_panel,
    )
    reject(
        "unsupported bank layout",
        ir.replace('banks = "colored"', 'banks = "split"', 1),
        full_panel,
    )
    if "handoff_steps =" in ir:
        two_step = re.sub(
            r"handoff_steps = \d+", "handoff_steps = 2", ir, count=1
        )
    else:
        two_step = ir.replace(
            "bdl.program {", "bdl.program {handoff_steps = 2 : i64, ", 1
        )
    reject("two-step handoff with alternating K", two_step, full_panel)
    reject(
        "missing first B marker",
        line_change(
            first_b, lambda line: line.replace("first = true", "first = false")
        ),
        first_step,
    )
    reject(
        "later K cannot inherit",
        line_change(
            other_b, lambda line: line.replace(">", ", first = true>", 1)
        ),
        first_step,
    )
    for item, role in ((a, "A"), (seed, "C")):
        reject(
            f"{role} cannot use the B predicate",
            line_change(
                item, lambda line: line.replace(">", ", first = true>", 1)
            ),
            invalid_role,
        )
    reject(
        "wrong inherited K offset",
        line_change(
            first_b,
            lambda line: re.sub(
                r"addr = \d+",
                f"addr = {first_b.fields['addr'] + plan['target']['mma_k']}",
                line,
                count=1,
            ),
        ),
        first_step,
    )
    old = next(
        item for item in ops if item.op == "rvm.mma" and item.guard == -1
    )
    early = lines.copy()
    del early[first_b.line]
    early.insert(old.start, lines[first_b.line])
    reject(
        "inherited B still has old readers",
        "".join(early),
        "physical M register overwritten with outstanding readers",
    )

    c_negative = []

    def reject_c(name, broken, reason):
        assert broken != mutation_c
        try:
            prove_c(mutation_plan, broken)
        except AssertionError as error:
            assert reason in str(error), (name, str(error))
            c_negative.append(name)
        else:
            raise AssertionError(f"accepted corrupted emitted C: {name}")

    reject_c(
        "global tile parity cannot replace inner M parity",
        mutation_c.replace("(m & 1)", "((n * 3 + m) & 1)", 1),
        "expected",
    )
    reject_c(
        "missing stripe-head load predicate",
        re.sub(r"if \(m == 0\) (bdl_mload_b(?:_k)?\()", r"\1", mutation_c),
        "missing or extra physical-load predicate",
    )
    reject_c(
        "inverted stripe-head load predicate",
        re.sub(
            r"if \(m == 0\) (bdl_mload_b(?:_k)?\()",
            r"if (m != 0) \1",
            mutation_c,
        ),
        "wrong first-B inheritance predicate",
    )
    if "k_flip" in mutation_c:
        wrong_b = re.sub(
            r"(bdl_mload_b(?:_k)?\([^\n;]*)\bk_flip\b", r"\g<1>0", mutation_c
        )
    else:
        forward, reverse = mutation_c.split("      } else {\n", 1)

        # Change a non-inherited reverse-body B operand back to forward K.
        def wrong_offset(match):
            physical = int(match[2])
            logical = plan["tk"] - plan["target"]["mma_k"] - physical
            return match[1] + str(logical) + match[3]

        reverse, count = re.subn(
            r"(        bdl_mload_b\(\d+, baseB \+ \d+ \+ )(\d+)(, \d+\);)",
            wrong_offset,
            reverse,
            count=1,
        )
        assert count == 1
        wrong_b = forward + "      } else {\n" + reverse
    reject_c(
        "B must use the same physical K reversal as A", wrong_b, "expected"
    )
    return {
        "common": common,
        "geometry_proofs": proofs,
        "verifier_negative": passed,
        "emitted_c_negative": c_negative,
        "kernel_executed": False,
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
