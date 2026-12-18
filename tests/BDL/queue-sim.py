# RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/relu.mlir --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-optimize --bdl-plan="mode=double-buffer resident=true" --bdl-emit --bdl-verify --bdl-print-plan -o /dev/null 2> %t.json
# RUN: sed 's/768/2304/g' %S/../../examples/BDLv1Mini/gemm/panels.mlir \
# RUN:   | buddy-opt --aref-tile-gemm --kernel-contract-annotate --convert-contract-to-aref --aref-optimize --bdl-plan="mode=merge-ab-drain" --bdl-emit --bdl-verify --bdl-print-plan -o /dev/null 2> %t.long.json
# RUN: %PYTHON %s %t.json %t.long.json
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Mutate verified issue sequences and test the simulator independently."""

import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[2] / "examples" / "BDLv1Mini" / "tools"
    ),
)
import gemm
from simulator import Machine

plan = json.loads(Path(sys.argv[1]).read_text())
data = gemm.inputs(plan, 17)
expected = gemm.reference(plan, *data)
for limit in (0, 1, 3):
    result, counts = Machine(plan, *data, queue_limit=limit).run()
    np.testing.assert_array_equal(expected, result)
    assert bool(counts.get("backpressure")) == bool(limit)

program = plan["program"]


def index(op, **fields):
    return next(
        i
        for i, insn in enumerate(program)
        if insn["op"] == op and all(insn[k] == v for k, v in fields.items())
    )


def reject_program(reason, altered, inputs):
    for limit in (0, 1, 3):
        try:
            Machine(altered, *inputs, queue_limit=limit).run()
        except ValueError as err:
            assert reason in str(err), err
        else:
            raise AssertionError(
                f"simulator missed {reason} with limit {limit}"
            )


def reject(reason, pos, length=1, *replacement):
    altered = copy.deepcopy(plan)
    altered["program"][pos : pos + length] = replacement
    reject_program(reason, altered, data)


dma = index("dma.load", role="A")
wait = index("event.wait", id=0)
a = index("rvm.load", role="A")
b = index("rvm.load", role="B")
store = index("dma.store")
relu = index("rvv.relu")
reject("rebound", dma, 0, program[index("event.bind", id=0)])
reject("descriptor reused", dma, 0, program[dma])
# With a single FIFO entry the A transfer already retired to make room
# for B. The issuer still has no permission to reuse its descriptor.
reject("descriptor reused", wait, 0, program[dma])
reject("conditional DMA", dma, 1, dict(program[dma], first=True))
reject(
    "wrong DMA event",
    dma,
    1,
    program[index("event.bind", id=1)],
    dict(program[dma], id=1),
)
reject("outside descriptor", dma, 1, dict(program[dma], panel=99))
reject("misaligned", dma, 1, dict(program[dma], addr=program[dma]["addr"] + 1))
reject(
    "crosses a bank", dma, 1, dict(program[dma], addr=program[dma]["addr"] - 32)
)
reject("deadlock", dma, 0, program[wait])
reject("wrong event count", wait, 1, dict(program[wait], count=1))
reject("deadlock", wait, 1, dict(program[wait], first=False))
reject("invalid wait", wait, 1, dict(program[wait], count=65536))
reject("interrupted event handshake", index("event.ack"))
reject("interrupted event handshake", index("event.ack", id=0), 0, program[a])
reject("interrupted event handshake", index("rvm.arrive") + 1, 0, program[relu])
reject("matrix access before DMA completion", wait, 0, program[a])
reject(
    "pending matrix read",
    dma,
    0,
    program[index("rvm.load", role="C")],
    dict(program[dma], addr=program[index("rvm.load", role="C")]["addr"]),
)
reject("wrong A/B", b, 1, dict(program[b], role="A"))
reject("uninitialized register", a)
reject("crosses a page", a, 1, dict(program[a], addr=program[a]["addr"] + 512))
reject("unwritten SPM", index("rvm.store"))
reject("incomplete RVV ReLU", relu, 1, dict(program[relu], count=1))
reject("missing RVV ReLU", relu, 2)
reject("before RVV completion", index("rvv.fence"))
reject("missing final DMA completion", store - 1, len(program) - store + 1)
reject("work in flight", store + 1, len(program) - store - 1)

# A legal register tuple with a wrong A source still has to change the
# numerical result. This catches accidental substitution of a whole GEMM.
changed = copy.deepcopy(plan)
mma = index("rvm.mma")
changed["program"][mma]["lhs"] = program[a + 1]["reg"]
actual, _ = Machine(changed, *data).run()
assert not np.array_equal(actual, expected)

# Repeated two-panel periods must advance the DMA coordinates. An input
# wait may release earlier RVM readers only in the opt-in drain mode.
long_plan = json.loads(Path(sys.argv[2]).read_text())
assert long_plan["phases"]["repetitions"] == 4
inputs = gemm.inputs(long_plan, 19)
expected = gemm.reference(long_plan, *inputs)
for limit in (0, 1, 3):
    result, _ = Machine(long_plan, *inputs, queue_limit=limit).run()
    np.testing.assert_array_equal(result, expected)
reject_program(
    "pending matrix read", dict(long_plan, mode="double-buffer"), inputs
)
