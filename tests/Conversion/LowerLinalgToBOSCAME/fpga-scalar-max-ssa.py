# RUN: %PYTHON %s %t buddy-opt buddy-translate llc 2>&1 | FileCheck %s
"""Execute scalar max lowering, including NaNs, signed zero, seeds and tails."""

import ctypes
import random
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OPTION = "scalar-f32-max-reductions=true"
KINDS = ("maxnumf", "maximumf", "maximumnumf")
NAN = "NaN"


def checked(binary, source, *flags):
    result = subprocess.run(
        [str(binary), "-", *flags], input=source, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def number(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def isnan(word):
    return word == NAN or (word & 0x7FFFFFFF) > 0x7F800000


def combine(kind, left, right):
    if isnan(left) or isnan(right):
        if kind == "maximumf" or (isnan(left) and isnan(right)):
            return {NAN}
        return {right if isnan(left) else left}
    if not (left & 0x7FFFFFFF) and not (right & 0x7FFFFFFF):
        if kind == "maxnumf":
            return {left, right}
        return {left & right}  # +0 wins unless both operands are -0.
    return {left if number(left) > number(right) else right}


def expected(kind, values, initial=None, count=1, padding=0):
    current = {initial} if initial is not None else {values[0]}
    for iteration in range(count):
        start = 1 if initial is None and iteration == 0 else 0
        for word in values[start:] + [0] * padding:
            current = {v for acc in current for v in combine(kind, acc, word)}
    return current


def function(text, name):
    match = re.search(
        r"^define[^\n]* @" + name + r"\([^\n]*\).*?^}\n", text, re.M | re.S
    )
    assert match, name
    return match[0]


def source():
    functions = []
    for kind in KINDS:
        for lanes in (1, 16, 17):
            for seeded in (False, True):
                name = f"{kind}{lanes}_{int(seeded)}"
                seed = (
                    "%seed = arith.bitcast %initial : i32 to f32"
                    if seeded
                    else ""
                )
                acc = ", %seed" if seeded else ""
                functions.append(f"""
  func.func @{name}(%x: memref<{lanes}xf32>, %initial: i32) -> i32
      attributes {{llvm.emit_c_interface}} {{
    %c0 = arith.constant 0 : index
    {seed}
    %v = vector.load %x[%c0] : memref<{lanes}xf32>, vector<{lanes}xf32>
    %r = vector.reduction <{kind}>, %v{acc} : vector<{lanes}xf32> into f32
    %bits = arith.bitcast %r : f32 to i32
    return %bits : i32
  }}
""")
        functions.append(f"""
  func.func @{kind}_loop(%x: memref<33xf32>, %initial: i32, %count: index)
      -> i32 attributes {{llvm.emit_c_interface}} {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %seed = arith.bitcast %initial : i32 to f32
    %r = scf.for %i = %c0 to %count step %c1 iter_args(%acc = %seed) -> f32 {{
      %a = vector.load %x[%c0] : memref<33xf32>, vector<16xf32>
      %s = vector.reduction <{kind}>, %a, %acc : vector<16xf32> into f32
      %b = vector.load %x[%c16] : memref<33xf32>, vector<17xf32>
      %t = vector.reduction <{kind}>, %b, %s : vector<17xf32> into f32
      scf.yield %t : f32
    }}
    %bits = arith.bitcast %r : f32 to i32
    return %bits : i32
  }}
  func.func @{kind}_padded(%x: memref<768xf32>, %initial: i32) -> i32
      attributes {{llvm.emit_c_interface}} {{
    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c768 = arith.constant 768 : index
    %c1024 = arith.constant 1024 : index
    %zero = arith.constant dense<0.0> : vector<16xf32>
    %seed = arith.bitcast %initial : i32 to f32
    %valid = scf.for %i = %c0 to %c768 step %c16
        iter_args(%acc = %seed) -> f32 {{
      %v = vector.load %x[%i] : memref<768xf32>, vector<16xf32>
      %r = vector.reduction <{kind}>, %v, %acc : vector<16xf32> into f32
      scf.yield %r : f32
    }}
    %padded = scf.for %i = %c768 to %c1024 step %c16
        iter_args(%acc = %valid) -> f32 {{
      %r = vector.reduction <{kind}>, %zero, %acc : vector<16xf32> into f32
      scf.yield %r : f32
    }}
    %bits = arith.bitcast %padded : f32 to i32
    return %bits : i32
  }}
  func.func @{kind}_tail(%x: memref<17xf32>, %initial: i32) -> i32
      attributes {{llvm.emit_c_interface}} {{
    %c0 = arith.constant 0 : index
    %pad = arith.constant -3.0 : f32
    %seed = arith.bitcast %initial : i32 to f32
    %v = vector.transfer_read %x[%c0], %pad {{in_bounds = [false]}}
      : memref<17xf32>, vector<32xf32>
    %r = vector.reduction <{kind}>, %v, %seed : vector<32xf32> into f32
    %bits = arith.bitcast %r : f32 to i32
    return %bits : i32
  }}
""")
    return "module {\n" + "".join(functions) + "}\n"


GATES = """
module {
  func.func @f64_max(%v: vector<16xf64>, %s: f64) -> f64 {
    %r = vector.reduction <maxnumf>, %v, %s : vector<16xf64> into f64
    return %r : f64
  }
  func.func @integer_max(%v: vector<16xi32>, %s: i32) -> i32 {
    %r = vector.reduction <maxsi>, %v, %s : vector<16xi32> into i32
    return %r : i32
  }
  func.func @add(%v: vector<16xf32>, %s: f32) -> f32 {
    %r = vector.reduction <add>, %v, %s : vector<16xf32> into f32
    return %r : f32
  }
}
"""

UNSUPPORTED = {
    "scalable": """
  func.func @unsupported(%v: vector<[16]xf32>, %s: f32) -> f32 {
    %r = vector.reduction <KIND>, %v, %s : vector<[16]xf32> into f32
    return %r : f32
  }
""",
    "rank-zero": """
  func.func @unsupported(%v: vector<f32>, %s: f32) -> f32 {
    %r = vector.reduction <KIND>, %v, %s : vector<f32> into f32
    return %r : f32
  }
""",
    "masked": """
  func.func @unsupported(%v: vector<16xf32>, %s: f32, %mask: vector<16xi1>) -> f32 {
    %r = vector.mask %mask { vector.reduction <KIND>, %v, %s : vector<16xf32> into f32 }
      : vector<16xi1> -> f32
    return %r : f32
  }
""",
    "parallel": """
  func.func @unsupported(%v: vector<16xf32>, %s: f32, %out: memref<4xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.parallel (%i) = (%c0) to (%c4) step (%c1) {
      %r = vector.reduction <KIND>, %v, %s : vector<16xf32> into f32
      memref.store %r, %out[%i] : memref<4xf32>
      scf.reduce
    }
    return
  }
""",
}


class Memref(ctypes.Structure):
    _fields_ = [
        ("allocated", ctypes.POINTER(ctypes.c_float)),
        ("aligned", ctypes.POINTER(ctypes.c_float)),
        ("offset", ctypes.c_int64),
        ("size", ctypes.c_int64),
        ("stride", ctypes.c_int64),
    ]


def execute(library, name, values, initial, wanted, count=None):
    words = [0x4F400001] * 16 + values + [0x4F400001] * 16
    storage = (ctypes.c_uint32 * len(words))(*words)
    pointer = ctypes.cast(
        ctypes.byref(storage, 64), ctypes.POINTER(ctypes.c_float)
    )
    descriptor = Memref(pointer, pointer, 0, len(values), 1)
    kernel = getattr(library, "_mlir_ciface_" + name)
    kernel.argtypes = [ctypes.POINTER(Memref), ctypes.c_uint32]
    args = [ctypes.byref(descriptor), initial]
    if count is not None:
        kernel.argtypes.append(ctypes.c_int64)
        args.append(count)
    kernel.restype = ctypes.c_uint32
    actual = kernel(*args)
    assert list(storage) == words, name + " changed source or guard"
    valid = (
        any(isnan(word) for word in wanted)
        if isnan(actual)
        else actual in wanted
    )
    assert valid, (name, hex(actual), wanted, values, hex(initial), count)


def main():
    work, binary, translate, llc = Path(sys.argv[1]), *sys.argv[2:]
    work.mkdir(parents=True, exist_ok=True)
    original = source()
    default = checked(binary, original, "--lower-bosc-ame")
    disabled = checked(
        binary, original, "--lower-bosc-ame=scalar-f32-max-reductions=false"
    )
    assert default == disabled, "the pass must remain default-off"
    assert default.count("llvm.intr.vector.reduce.fmax") == 33
    lowered = checked(binary, original, "--lower-bosc-ame=" + OPTION)
    assert "vector.reduce" not in lowered
    assert "scalar_ordered_snapshot" not in lowered
    llvm_ir = checked(translate, lowered, "--buddy-to-llvmir")
    for kind in KINDS:
        for suffix, stores, lanes in (
            ("16_1", 1, 16),
            ("17_0", 1, 17),
            ("_loop", 2, 17),
            ("_padded", 2, 16),
            ("_tail", 1, 32),
        ):
            body = function(llvm_ir, kind + suffix)
            # The transfer lowering has its own bounded temporary in _tail.
            if suffix != "_tail":
                assert len(re.findall(r"\balloca\b", body)) == 1, body
            assert re.search(rf"alloca float, i64 {lanes}, align 16", body), (
                body
            )
            entry = re.split(r"^\w[^\n]*:", body, maxsplit=1, flags=re.M)[0]
            assert "alloca" in entry, "snapshot allocated inside a loop"
            assert body.count("store volatile <") == stores, body
            assert body.count("load volatile float") == stores + (
                suffix == "17_0"
            ), body
            intrinsic = {
                "maxnumf": "maxnum",
                "maximumf": "maximum",
                "maximumnumf": "maximumnum",
            }[kind]
            assert (
                body.count("call float @llvm." + intrinsic + ".f32") == stores
            ), body
            assert "extractelement" not in body and "vector.reduce" not in body
    assert checked(binary, GATES, "--lower-bosc-ame") == checked(
        binary, GATES, "--lower-bosc-ame=" + OPTION
    )
    for kind in KINDS:
        for name, body in UNSUPPORTED.items():
            result = subprocess.run(
                [binary, "-", "--lower-bosc-ame=" + OPTION],
                input="module {\n" + body.replace("KIND", kind) + "}\n",
                text=True,
                capture_output=True,
            )
            assert result.returncode != 0, (
                name,
                kind,
                "silently retained vector max",
            )
            assert "scalar-f32-max-reductions requires" in result.stderr, (
                result.stderr
            )
            assert "LLVM ERROR" not in result.stderr, result.stderr
        fast = f"""module {{func.func @fast(%v: vector<16xf32>, %s: f32) -> f32 {{
          %r = vector.reduction <{kind}>, %v, %s fastmath<nnan, nsz> : vector<16xf32> into f32
          return %r : f32
        }}}}"""
        fast_ir = checked(
            translate,
            checked(binary, fast, "--lower-bosc-ame=" + OPTION),
            "--buddy-to-llvmir",
        )
        assert "call nnan nsz float @llvm." in fast_ir, fast_ir
        assert "vector.reduce" not in fast_ir
    tile = checked(
        binary,
        original.replace(
            "module {", 'module attributes {bosc_ame.target = "nr-fpga"} {', 1
        ),
        "--lower-bosc-ame-tile=" + OPTION,
    )
    assert "vector.reduce" not in tile
    combined = checked(
        binary,
        GATES,
        "--lower-bosc-ame=" + OPTION + " scalar-f32-ordered-reductions=true",
    )
    assert "vector.reduce.fadd" not in combined
    assembly = checked(
        llc,
        llvm_ir,
        "-O2",
        "-mtriple=riscv64",
        "-mattr=+m,+a,+f,+d,+v",
        "-target-abi=lp64d",
    )
    assert "vfred" not in assembly, assembly
    assert re.search(r"\bflw\b", assembly) and re.search(
        r"\bfmax\.s\b", assembly
    )
    # Confirm scalar maxnum has no vector seed/result handoff.
    maxnum_body = assembly.split("maxnumf16_1:", 1)[1].split(".Lfunc_end", 1)[0]
    assert "vfmv" not in maxnum_body and "fmax.s" in maxnum_body, maxnum_body
    (work / "max.mlir").write_text(lowered)
    (work / "max.ll").write_text(llvm_ir)
    (work / "max.s").write_text(assembly)
    clang = REPO / "llvm/build/bin/clang"
    if not clang.is_file():
        clang = shutil.which("clang")
    library_path = work / "max.so"
    result = subprocess.run(
        [
            str(clang),
            "-O2",
            "-shared",
            "-fPIC",
            "-ffp-contract=off",
            str(work / "max.ll"),
            "-o",
            str(library_path),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    library = ctypes.CDLL(str(library_path.resolve()))
    cases = 0
    for kind in KINDS:
        for lanes in (1, 16, 17):
            directed = [
                [bits(-2.0)] * lanes,
                [0x80000000] * lanes,
                [0] * lanes,
                [0x80000000] * (lanes - 1) + [0],
                [0x7FC12345] * lanes,
                [0x7F800001] * lanes,
                [0x7F800000] + [0xFF800000] * (lanes - 1),
            ]
            for lane in range(lanes):
                values = [bits(0.235595703125)] * lanes
                values[lane] = bits(0.239990234375)
                directed += [
                    values,
                    [bits(-2.0)] * lane
                    + [0x7FC54321]
                    + [bits(-2.0)] * (lanes - lane - 1),
                ]
            rng = random.Random(735 + lanes)
            directed += [
                [
                    bits(rng.randint(-1000000, 1000000) / 1024)
                    for _ in range(lanes)
                ]
                for _ in range(10)
            ]
            for seeded in (False, True):
                for values in directed:
                    for initial in (
                        0xFF800000,
                        0x7FC12345,
                        bits(10.0),
                        0x80000000,
                    ):
                        wanted = expected(
                            kind, values, initial if seeded else None
                        )
                        execute(
                            library,
                            f"{kind}{lanes}_{int(seeded)}",
                            values,
                            initial,
                            wanted,
                        )
                        cases += 1
        values = [bits(-2.0)] * 33
        values[0], values[16], values[32] = bits(2.0), bits(3.0), bits(4.0)
        for count in (0, 1, 2, 1000):
            execute(
                library,
                kind + "_loop",
                values,
                0xFF800000,
                expected(kind, values, 0xFF800000, count),
                count,
            )
            cases += 1
        for values in (
            [bits(-2.0)] * 768,
            [0x80000000] * 768,
            [0x7FC12345] * 768,
            [bits(1.0)] * 767 + [bits(4.0)],
        ):
            execute(
                library,
                kind + "_padded",
                values,
                0xFF800000,
                expected(kind, values, 0xFF800000, padding=256),
            )
            cases += 1
        for values in (
            [bits(-5.0)] * 17,
            [bits(-5.0)] * 16 + [bits(4.0)],
            [0x7FC12345] * 17,
        ):
            execute(
                library,
                kind + "_tail",
                values,
                0xFF800000,
                expected(kind, values + [bits(-3.0)] * 15, 0xFF800000),
            )
            cases += 1
    # CHECK: PASS max scalar SSA:
    print(
        f"PASS max scalar SSA: {cases} executed cases, three max semantics, seeds, NaNs, signed zeros, tails, guards, scope and RVV codegen"
    )


if __name__ == "__main__":
    main()
