# RUN: %PYTHON %s %S/Inputs
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check the initial producer split using low-level verification and C text.

No numerical kernel, instruction interpreter or device model is executed.
A legal, partitioned producer scope supplies the unsplit reference emission.
"""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path


def function_body(c, name):
    """Extract a complete generated C function, preserving its exact text."""
    matches = list(re.finditer(rf"\bvoid {name}\(void\) \{{", c))
    assert len(matches) == 1, f"expected one {name} definition"
    opening = matches[0].end() - 1
    depth = 1
    for position in range(opening + 1, len(c)):
        depth += (c[position] == "{") - (c[position] == "}")
        if not depth:
            return c[opening + 1 : position]
    raise AssertionError(f"unterminated {name}")


def remove_initial_scopes(body):
    """Remove the constant tile-zero reference scopes without interpreting C."""
    count = 0
    while match := re.search(r"(?m)^ +if \(!m && !n\) \{\n", body):
        opening = match.end() - 2
        depth = 1
        for position in range(opening + 1, len(body)):
            depth += (body[position] == "{") - (body[position] == "}")
            if not depth:
                assert body[position + 1] == "\n"
                body = body[: match.start()] + body[position + 2 :]
                count += 1
                break
        else:
            raise AssertionError("unterminated tile-zero scope")
    assert count >= 2 and count % 2 == 0
    return body, count


def calls(body):
    return re.findall(r"\b(bdl_\w+)\(([^;\n]*)\);", body)


def expected_producers(plan):
    program = plan["program"]
    assert program[0]["op"] == "tile.begin" and program[0]["delta"] == 0
    end = next(i for i, item in enumerate(program) if item["op"] == "tile.end")
    result = []
    for item in program[1:end]:
        if item["op"] == "rvm.config":
            result.append(("bdl_config", ""))
        elif item["op"] == "event.bind":
            result.append(("bdl_bind", str(item["id"])))
        else:
            assert item["op"] == "dma.load" and item["role"] in "ABC"
            panel = item["panel"] if item["role"] in "AB" else 0
            addr = item["addr"]
            if item["role"] == "A" and plan.get("pin_first_a"):
                slots = {
                    resource["slot"]: resource["addr"]
                    for resource in plan["resources"]["spm"]
                    if resource["role"] == "A"
                }
                addr += slots[plan["input_stages"]] - slots[0]
            result.append(
                (
                    f"bdl_dma_{item['role'].lower()}",
                    f"{item['desc']}, {item['id']}, {addr}, 0, {panel}",
                )
            )
    assert result[0] == ("bdl_config", "")
    assert {name for name, _ in result[2:]} == {
        "bdl_dma_a",
        "bdl_dma_b",
        "bdl_dma_c",
    }
    assert program[end + 1]["op"] == "event.wait"
    return result


def check(inputs, opt):
    translate = opt.with_name("buddy-translate")

    def verify(source):
        result = subprocess.run(
            [str(opt), "--bdl-verify", "--bdl-print-plan", "-o", os.devnull],
            input=source,
            text=True,
            capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stderr)

    def emit(source):
        result = subprocess.run(
            [str(translate), "--bdl-to-c"],
            input=source,
            text=True,
            capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout

    sources = {
        name: (inputs / filename).read_text()
        for name, filename in (
            ("forward", "column-handoff.mlir"),
            ("alternating", "k-residency.mlir"),
            ("minimum-k", "k-residency-min-k.mlir"),
        )
    }
    forward = sources["forward"]
    for name in ("forward", "alternating"):
        sources[name + "-pinned-a"] = sources[name].replace(
            'pipeline = "both"', 'pin_first_a = true, pipeline = "both"', 1
        )
    sources["different-grid"] = re.sub(
        r"\bm = 96 : i64", "m = 160 : i64", forward, count=1
    )
    checked = []
    for name, source in sources.items():
        plan = verify(source)
        c = emit(source)
        assert (
            "static __attribute__((noinline)) void bdl_program_body(void) {"
            in c
        )
        public = function_body(c, "bdl_program")
        body = function_body(c, "bdl_program_body")
        assert calls(public) == expected_producers(plan) + [
            ("bdl_program_body", "")
        ]
        assert "for (" not in public and "if (" not in public
        assert calls(body)[0][0] == "bdl_wait"
        assert "bdl_config(" not in body and "if (!m && !n)" not in body
        assert c.count("bdl_config();") == 1
        assert c.count("bdl_program_body();") == 1
        # This is a legal explicit issue stream with the exact same ordered
        # hardware operations, partitioned into two tile-zero scopes. The
        # incomplete first scope makes it use the ordinary emitter path.
        partitioned = source.replace(
            "    bdl.rvm.config\n",
            "    bdl.rvm.config\n"
            "    bdl.tile.end\n"
            "    bdl.tile.begin <delta = 0>\n",
            1,
        )
        reference = verify(partitioned)
        assert [
            item
            for item in reference["program"]
            if not item["op"].startswith("tile.")
        ] == [
            item
            for item in plan["program"]
            if not item["op"].startswith("tile.")
        ]
        unsplit = emit(partitioned)
        assert "bdl_program_body" not in unsplit
        remainder, scopes = remove_initial_scopes(
            function_body(unsplit, "bdl_program")
        )
        assert body == remainder, f"changed non-prologue C in {name}"
        checked.append({"case": name, "reference_initial_scopes": scopes})

    # These complete explicit plans keep the ordinary entry and all lexical
    # HAL issue sites. Their schedules do not meet the single-step gate.
    for name in ("two-step-handoff.mlir", "prologue-panel.mlir"):
        source = (inputs / name).read_text()
        plan = verify(source)
        c = emit(source)
        assert "bdl_program_body" not in c
        body = function_body(c, "bdl_program")
        assert body.count("bdl_config();") == 1
        assert "if (!m && !n) {" in body
        expected = []
        for item in plan["program"]:
            op = item["op"]
            if op.startswith(("tile.", "repeat.")):
                continue
            if op.startswith("event."):
                expected.append("bdl_" + op.split(".")[1])
            elif op == "rvm.config":
                expected.append("bdl_config")
            elif op in ("dma.load", "dma.store"):
                expected.append("bdl_dma_" + item["role"].lower())
            elif op in ("rvm.mma", "rvm.mul"):
                expected.append("bdl_" + op.split(".")[1])
            elif op == "rvm.load":
                expected.append("bdl_mload_" + item["role"].lower())
            elif op == "rvm.store":
                expected.append("bdl_mstore")
            elif op in ("rvm.arrive", "rvv.arrive"):
                expected.append(
                    "bdl_m_arrive" if op.startswith("rvm.") else "bdl_v_arrive"
                )
            elif op == "rvv.add":
                expected.append("bdl_v_add")
            else:
                raise AssertionError(f"unexpected fixture operation {op}")
        assert [name for name, _ in calls(body)] == expected
        checked.append({"case": name, "ordinary_issue_sites": len(expected)})
    return {"static_only": True, "simulator_run": False, "checks": checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--opt", type=Path, default=os.environ.get("BUDDY_OPT"))
    args = parser.parse_args()
    assert args.opt is not None, "--opt or BUDDY_OPT must identify buddy-opt"
    print(json.dumps(check(args.inputs, args.opt), indent=2))


if __name__ == "__main__":
    main()
