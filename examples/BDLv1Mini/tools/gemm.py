# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Generate supported Linalg entries and independent numerical test vectors."""

import numpy as np


def source(m, n, k, layout="kn", initial="inplace", relu=False):
    if min(m, n, k) < 0 or layout not in ("kn", "nk", "strided"):
        raise ValueError(
            "expected static nonnegative dimensions and kn, nk or strided layout"
        )
    if initial not in ("zero", "inplace", "separate"):
        raise ValueError("expected zero, inplace or separate initialization")
    a = f"memref<{m}x{k}xi8>"
    b = f"memref<{k}x{n}xi8>"
    d = f"memref<{m}x{n}xi32>"
    maps = ""
    if layout == "nk":
        b = f"memref<{n}x{k}xi8>"
        maps = """ indexing_maps = [
      affine_map<(m, n, k) -> (m, k)>,
      affine_map<(m, n, k) -> (n, k)>,
      affine_map<(m, n, k) -> (m, n)>]"""
    elif layout == "strided":
        b = f"memref<{k}x{n}xi8, strided<[1, {k}]>>"
    c = f"%c: {d}, " if initial == "separate" else ""
    lines = [
        "module {",
        f"  func.func @gemm(%a: {a}, %b: {b}, {c}%d: {d}) {{",
    ]
    if initial == "zero" or relu:
        lines.append("    %zero = arith.constant 0 : i32")
    if initial == "zero":
        lines.append(f"    linalg.fill ins(%zero : i32) outs(%d : {d})")
    elif initial == "separate":
        lines.append(f"    memref.copy %c, %d : {d} to {d}")
    lines += [
        f"    linalg.matmul{maps}",
        f"      ins(%a, %b : {a}, {b}) outs(%d : {d})",
    ]
    if relu:
        lines += [
            "    linalg.generic {",
            "      indexing_maps = [affine_map<(m, n) -> (m, n)>],",
            '      iterator_types = ["parallel", "parallel"]',
            f"    }} outs(%d : {d}) {{",
            "    ^bb0(%x: i32):",
            "      %y = arith.maxsi %x, %zero : i32",
            "      linalg.yield %y : i32",
            "    }",
        ]
    return "\n".join([*lines, "    return", "  }", "}", ""])


def inputs(plan, seed):
    m, n, k = (plan[key] for key in ("m", "n", "k"))
    b_shape = (n, k) if plan["nk"] else (k, n)
    if not m or not n:
        # The verified empty entry performs no loads. Preserve its ABI
        # shapes even if the unused input would exceed host or board RAM.
        return (
            np.broadcast_to(np.int8(0), (m, k)),
            np.broadcast_to(np.int8(0), b_shape),
            np.empty((m, n), dtype=np.int32),
        )
    rng = np.random.default_rng(seed)
    a = rng.integers(-128, 128, (m, k), dtype=np.int8)
    b = rng.integers(-128, 128, b_shape, dtype=np.int8)
    c = rng.integers(-(2**31), 2**31, (m, n), dtype=np.int32)
    # Include both signed overflow boundaries and nonuniform random columns.
    a[0] = -128
    columns = b if plan["nk"] else b.T
    columns[0] = -128
    c[0, 0] = 2**31 - 1
    if n > 1:
        columns[1] = 127
        c[0, 1] = -(2**31)
    return a, b, c


def reference(plan, a, b, c):
    """Whole-matrix i64 oracle, separate from the device interpreter."""
    if not c.size:
        return np.empty_like(c)
    value = a.astype(np.int64) @ (b.T if plan["nk"] else b).astype(np.int64)
    if plan["init"]:
        value += c
    wrapped = value.astype(np.int32)
    if plan["relu"]:
        np.maximum(wrapped, 0, out=wrapped)
    return wrapped
