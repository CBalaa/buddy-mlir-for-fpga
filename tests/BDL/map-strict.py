# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check the connection between verified ARef V3 schedules and emitted BDL."""

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(os.environ["BUDDY_SRC_ROOT"])
EXAMPLE = ROOT / "examples/BDLv1Mini"
SOURCE = (EXAMPLE / "gemm/relu.mlir").read_text()
EMIT = ("--bdl-plan-verify", "--bdl-emit", "--bdl-verify")


def run(source, *passes, error=None):
    result = subprocess.run(
        [os.environ["BUDDY_OPT"], *passes],
        text=True,
        input=source,
        capture_output=True,
    )
    if error:
        assert result.returncode == 1 and error in result.stderr, result.stderr
    else:
        assert result.returncode == 0, result.stderr
    return result


def convert(source):
    return run(
        source,
        "--aref-tile-gemm",
        "--kernel-contract-annotate",
        "--kernel-contract-verify",
    ).stdout


def schedule(contract_ir, options):
    return run(
        contract_ir,
        f"--convert-contract-to-aref={options}",
        "--aref-verify",
    ).stdout


def emit(ir, mapper="--bdl-map"):
    result = run(ir, mapper, *EMIT, "--bdl-print-plan")
    return json.loads(result.stderr)


# Restrict the effective prefetch depth and output window independently.
# Inspect the emitted operations to catch a policy change in metadata alone.
ir = convert(SOURCE)
for options, expected in (
    ("depth=2 window=4", "both"),
    ("depth=1 window=4", "inter"),
    ("depth=2 window=1", "intra"),
    ("depth=1 window=1", "serial"),
):
    plan = emit(schedule(ir, f"pipeline=both {options}"))
    assert plan["pipeline"] == expected
    ops = plan["program"]
    guards = {i["delta"] for i in ops if i["op"] == "tile.begin"}
    inter = expected in ("both", "inter")
    assert guards == ({-1, 0, 1, 2} if inter else set())
    mma = next(pc for pc, i in enumerate(ops) if i["op"] == "rvm.mma")
    second = next(
        pc
        for pc, i in enumerate(ops)
        if i["op"] == "dma.load" and i["panel"] == 1
    )
    assert (second < mma) == (expected in ("both", "intra"))

both = schedule(ir, "pipeline=both")
assert emit(both, "--bdl-map=depth=1")["pipeline"] == "serial"
unscheduled = re.sub(r'aref\.pipeline = "both",?\s*', "", both)
assert unscheduled != both
run(unscheduled, "--bdl-map", error="expected a scheduled ARef function")
for option in ("pipeline=serial", "order=mn"):
    run(both, f"--bdl-map={option}", error="set pipeline and order")

# A single K panel across 16 output tiles. More copy units change the
# first three DMA submissions. More matrix units change when the previous
# tile's postprocessing starts relative to the current tile's MMAs.
grid = convert(
    SOURCE.replace("65x", "128x").replace("19x", "128x").replace("257x", "64x")
)


def placement(resource=None):
    machine = json.loads((EXAMPLE / "machines/ideal.json").read_text())
    if resource:
        machine["resources"][resource].update(num_units=16, num_issuers=16)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ideal.json"
        path.write_text(json.dumps(machine))
        scheduled = schedule(grid, f'pipeline=both machine="{path}"')
    # The schedule embeds the machine and must survive file removal.
    ops = emit(scheduled)["program"]
    roles = [i["role"] for i in ops if i["op"] == "dma.load"]
    first_post = next(pc for pc, i in enumerate(ops) if i["op"] == "rvv.relu")
    return "".join(roles[:3]), sum(
        i["op"] == "rvm.mma" for i in ops[:first_post]
    )


assert placement() == ("CAB", 1)
assert placement("matrix") == ("CAB", 32)
assert placement("copy") == ("BAC", 1)

# A storage dependency on an original, shared scratch tile can be proven
# redundant when mapping to physically distinct slots. Keep these accepted.
for name in ("shared", "unrolled"):
    source = (ROOT / f"tests/ARef/{name}.mlir").read_text()
    if name == "shared":
        # Span two physical panels even with a 256-wide target microkernel.
        source = source.replace("16", "512")
    staged = run(
        source, "--kernel-contract-annotate", "--kernel-contract-verify"
    ).stdout
    plan = emit(schedule(staged, "pipeline=both"))
    if name == "shared":
        assert plan["resources"]["k_panels"] == 2

# The same kernel also admits stricter, explicit completion constraints.
# Verify that these are legal on the ideal machine before asking the mapper
# to reject constraints that its hardware template cannot preserve.
copies = [
    line
    for line in both.splitlines()
    if "aref.copy" in line and "!aref.lease<write>" in line
]
first_cp, second_cp, third_cp = copies[0], copies[1], copies[2]
first_tok = first_cp.strip().split()[0]
relu_lines = [
    line
    for line in both.splitlines()
    if "aref.execute" in line and " : !aref.lease<modify>)" in line
]
relu_exec, next_relu_exec = relu_lines[0], relu_lines[1]
relu_tok = relu_exec.strip().split()[0]


def depend_copy(ir_text, copy_line, token):
    changed = copy_line.replace(
        " : !aref.lease<write>)",
        f", {token} : !aref.lease<write>, !aref.token)",
    )
    assert changed != copy_line
    return ir_text.replace(copy_line, changed, 1)


def depend_exec(ir_text, exec_line, token):
    changed = exec_line.replace(
        " : !aref.lease<modify>)",
        f", {token} : !aref.lease<modify>, !aref.token)",
    )
    assert changed != exec_line
    return ir_text.replace(exec_line, changed, 1)


for modified in (
    both.replace(second_cp, f"      aref.wait[{first_tok}]\n{second_cp}", 1),
    depend_copy(both, third_cp, first_tok),
    depend_exec(both, next_relu_exec, relu_tok),
):
    run(modified, "--aref-verify", "--aref-simulate")
    run(modified, "--bdl-map", error="cannot preserve")

# Both plans are independently valid. Transplant only the plan, retaining
# the serial source schedule and its receipt, then check both consumers.
serial = run(schedule(ir, "pipeline=serial"), "--bdl-map").stdout
parallel = run(both, "--bdl-map").stdout
for original in (serial, parallel):
    run(original, *EMIT)


def plan_attr(text):
    return re.search(r"bdl\.plan = \{.*?\}(?=, contract\.)", text)[0]


forged = serial.replace(plan_attr(serial), plan_attr(parallel))
assert forged != serial
for consumer in ("--bdl-plan-verify", "--bdl-emit"):
    run(forged, consumer, error="different ARef schedule or BDL plan")

# The receipt covers the physical projection even without an upstream
# --bdl-map call, and removing a receipt does not downgrade the checks.
for plan in (parallel, run(both, "--bdl-plan=pipeline=both").stdout):
    unsigned = re.sub(r'bdl\.mapped_from = "[a-f0-9]+", ', "", plan)
    assert unsigned != plan
    run(
        unsigned,
        "--bdl-plan-verify",
        error="different ARef schedule or BDL plan",
    )

# Auto traversal chooses the stripe that saves the most logical transfers.
# Each tall case can reuse B, each wide case A. A singleton prefers nm.
wide = convert(
    SOURCE.replace("65x", "SIZE").replace("19x", "65x").replace("SIZE", "19x")
)
small = convert(SOURCE.replace("65x", "19x"))
for text, order in ((ir, "nm"), (wide, "mn"), (small, "nm")):
    chosen = schedule(text, "pipeline=both order=auto")
    assert emit(chosen)["order"] == order
