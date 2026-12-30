# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check inline K addresses without executing kernels or device models.

The usual test needs Buddy tools and the existing low-level fixtures only.
Cross tools additionally compile the real HAL with an empty DMA header for
matrix-only probes. No vendor program, build script or device model runs.
"""

import argparse
import hashlib
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

FORWARD_C_SHA256 = {
    512: "1c27cbad1498349652bd83d9802358dd78126e24315c73a5a82c313194a23618",
    1024: "ad8b38e699da431e5a224ddc008d928555c9c1b65a457176554ed6e72812d96c",
}
GEOMETRY = """
#define BDL_M 32
#define BDL_N 64
#define BDL_K 256
#define BDL_TM 32
#define BDL_TN 64
#define BDL_TK 256
#define BDL_NK 1
#define BDL_INIT 1
#define BDL_INPLACE 0
#define BDL_RELU 0
"""


def run(command, *, source=None, reject=False):
    proc = subprocess.run(command, input=source, text=True, capture_output=True)
    assert (proc.returncode != 0) == reject, (command, proc.stderr)
    return proc


def normalize_helpers(c):
    """Recover the old address expression while retaining every other byte."""
    count = 0

    def replace(match):
        nonlocal count
        role, reg, base, mask, offset, stride = match.groups()
        assert 0 <= int(offset) <= 2047
        count += 1
        return (
            f"bdl_mload_{role}({reg}, {base} + ({offset} ^ {mask}), {stride})"
        )

    restored = re.sub(
        r"bdl_mload_([ab])_k\((\d+), (base[AB] \+ \d+), (k_flip), (\d+), (\d+)\)",
        replace,
        c,
    )
    assert "_k(" not in restored
    return restored, count


def check_emitter(inputs, opt, proof, driver):
    result, forward = {}, {}
    sources = {
        filename: (inputs / filename).read_text()
        for filename in (
            "k-residency.mlir",
            "k-residency-min-k.mlir",
            "two-step-handoff.mlir",
            "prologue-panel.mlir",
        )
    }
    for size in FORWARD_C_SHA256:
        sources[f"forward-{size}"] = run(
            [
                str(driver),
                str(inputs / "prologue-panel.mlir"),
                "--automatic=true",
                f"--m={size}",
                f"--n={size}",
                f"--k={size}",
            ]
        ).stdout
    for filename, ir in sources.items():
        plan = json.loads(
            run(
                [
                    str(opt),
                    "--bdl-verify",
                    "--bdl-print-plan",
                    "-o",
                    os.devnull,
                ],
                source=ir,
            ).stderr
        )
        c = run(
            [str(opt.with_name("buddy-translate")), "--bdl-to-c"], source=ir
        ).stdout
        calls = re.findall(r"\bbdl_mload_([abc])(_k)?\(([^;\n]*)\);", c)
        loads = [
            item
            for item in proof["COMMON"]["issues"](ir)
            if item.op == "rvm.load"
        ]
        assert len(calls) == len(loads)
        slots = {
            item["role"]: item["addr"]
            for item in plan["resources"]["spm"]
            if item["slot"] == 0
        }
        converted = relative = 0
        for item, (role, suffix, args) in zip(loads, calls):
            assert role.upper() == item.fields["role"]
            arguments = args.split(", ")
            assert int(arguments[0]) == item.fields["reg"]
            assert int(arguments[-1]) == item.fields["stride"]
            offset = item.fields["addr"] - slots[role.upper()]
            eligible = (
                item.guard not in (-1, 1)
                and plan.get("input_stages", 2) == 3
                and plan.get("banks") == "colored"
                and plan.get("k_order", "forward") == "alternating"
                and role in "ab"
                and 0 <= offset % plan["tk"] <= 2047
            )
            assert bool(suffix) == eligible, (filename, item, args)
            converted += bool(suffix)
            if item.guard in (-1, 1):
                assert not suffix
                relative += 1
        restored, count = normalize_helpers(c)
        assert count == converted
        if plan.get("k_order") == "alternating":
            assert (
                converted
                and plan["banks"] == "colored"
                and plan["input_stages"] == 3
            )
            addresses = proof["prove_c"](plan, c)
            assert proof["prove_c"](plan, restored) == addresses
            result[filename] = {"converted": converted, "addresses": addresses}
        else:
            assert c == restored and not converted
            result[filename] = {
                "converted": 0,
                "relative_loads_preserved": relative,
            }
        if filename.startswith("forward-"):
            size = int(filename.removeprefix("forward-"))
            assert (
                hashlib.sha256(c.encode()).hexdigest() == FORWARD_C_SHA256[size]
            )
            forward[size] = c
    assert result["two-step-handoff.mlir"]["relative_loads_preserved"]
    assert result["prologue-panel.mlir"]["relative_loads_preserved"]
    return result, forward


def check_hal(directory, runtime, device):
    gcc, objdump = device.PREFIX + "gcc", device.PREFIX + "objdump"
    if not shutil.which(gcc) or not shutil.which(objdump):
        return {
            "cross_compile": "skipped because cross compiler or objdump is unavailable"
        }
    # Only matrix Load probes expand. No DMA implementation is substituted.
    (directory / "dma.h").write_text(
        "// Matrix-only compile probe has no DMA calls.\n"
    )
    flags = [
        "-march=rv64imafdc_zicsr_zifencei_zve32x_zvl256b",
        "-mabi=lp64d",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DBDL_PATCH15",
        f"-I{runtime}",
        f"-I{directory}",
    ]
    checked = []
    for role in "ab":
        for offset in (0, 2047, -1, 2048):
            path = directory / f"hal-{role}-{offset}.c"
            path.write_text(
                GEOMETRY
                + '#include "bdl.h"\n'
                + f"void probe(uintptr_t base, uintptr_t mask) {{ bdl_mload_{role}_k(2, base, mask, {offset}, 256); }}\n"
            )
            reject = offset in (-1, 2048)
            proc = run(
                [
                    gcc,
                    *flags,
                    "-c",
                    str(path),
                    "-o",
                    str(path.with_suffix(".o")),
                ],
                reject=reject,
            )
            if reject:
                assert "K offset must fit" in proc.stderr
            else:
                dump = run([objdump, "-d", str(path.with_suffix(".o"))]).stdout
                code = [
                    (int(pc, 16), int(bits, 16), len(bits) // 2)
                    for pc, bits in re.findall(
                        r"^\s*([0-9a-f]+):\s+([0-9a-f]{4,8})\s+", dump, re.M
                    )
                ]
                chains = []
                for index, (pc, word, _) in enumerate(code):
                    if word & 0xFE00707F != 0xA800002B:
                        continue
                    assert index >= 2
                    xori, add = code[index - 2 : index]
                    assert xori[0] + xori[2] == add[0]
                    assert add[0] + add[2] == pc
                    chains.append(
                        device.verify_xor_k_chain(xori[1], add[1], word)
                    )
                assert chains == [(role, 2, offset)]
            checked.append(
                {"role": role, "offset": offset, "accepted": not reject}
            )
    return {"boundaries": checked}


def check_host(directory, runtime):
    compiler = os.environ.get("CC", "cc")
    if not shutil.which(compiler):
        return {"host_compile": "skipped because C compiler is unavailable"}
    source = (
        GEOMETRY
        + """
#define BDL_HOST_DEVICE 1
#define bdl_mload_a(reg, address, stride) (address)
#define bdl_mload_b(reg, address, stride) (address)
#include "bdl.h"
"""
    )
    count = 0
    for role in "ab":
        for base in (0, 0x10000000, 0x10002000, (1 << 64) - 4096):
            for mask in (0, 224, 4064):
                for offset in (0, 32, 96, 224, 2047):
                    expected = (base + (mask ^ offset)) % (1 << 64)
                    source += (
                        f"_Static_assert(bdl_mload_{role}_k(2, {base}ULL, {mask}ULL, {offset}, 256)"
                        f' == {expected}ULL, "effective address");\n'
                    )
                    count += 1
    path = directory / "host.c"
    path.write_text(source)
    run(
        [
            compiler,
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{runtime}",
            "-fsyntax-only",
            str(path),
        ]
    )
    return {"constant_addresses": count, "executed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--opt", type=Path, default=os.environ.get("BUDDY_OPT"))
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--driver", type=Path)
    args = parser.parse_args()
    if args.opt is None:
        parser.error("BUDDY_OPT or --opt is required")
    sys.path.insert(0, str(args.repo / "examples/BDLv1Mini/tools"))
    import device

    proof = runpy.run_path(str(Path(__file__).with_name("k-residency.py")))
    emitted, _ = check_emitter(
        Path(__file__).with_name("Inputs"),
        args.opt,
        proof,
        args.driver or args.opt.with_name("buddy-bdl-schedule-test"),
    )
    with tempfile.TemporaryDirectory(prefix="bdl-inline-address-") as work:
        directory = Path(work)
        runtime = args.runtime or args.repo / "examples/BDLv1Mini/runtime"
        result = {
            "emitted": emitted,
            "target": check_hal(directory, runtime, device),
            "host": check_host(directory, runtime),
            "kernel_executed": False,
            "simulator_used": False,
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
