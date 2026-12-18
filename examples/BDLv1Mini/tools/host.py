# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Run a synchronous MLIR kernel through the LLVM C memref ABI."""

import ctypes as ct
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


class MemRef(ct.Structure):
    _fields_ = [
        ("allocated", ct.c_void_p),
        ("aligned", ct.c_void_p),
        ("offset", ct.c_int64),
        ("sizes", ct.c_int64 * 2),
        ("strides", ct.c_int64 * 2),
    ]

    @classmethod
    def view(cls, array, shape, transpose):
        # The physical buffers are row-major. Supply the declared strides
        # even for zero-length views, where NumPy may report zero strides.
        strides = (shape[1], 1)
        if transpose:
            shape, strides = shape[::-1], strides[::-1]
        return cls(array.ctypes.data, array.ctypes.data, 0, shape, strides)


def compile_entry(llvm, mlir, work):
    llvm = Path(llvm).resolve()
    tools = llvm / "bin"
    lowered, ir, so = work / "lowered.mlir", work / "host.ll", work / "host.so"
    subprocess.run(
        [
            tools / "mlir-opt",
            mlir,
            "--convert-linalg-to-loops",
            "--expand-strided-metadata",
            "--lower-affine",
            "--convert-scf-to-cf",
            "--convert-index-to-llvm",
            "--convert-arith-to-llvm",
            "--finalize-memref-to-llvm",
            "--llvm-request-c-wrappers",
            "--convert-func-to-llvm",
            "--convert-cf-to-llvm",
            "--reconcile-unrealized-casts",
            "-o",
            lowered,
        ],
        check=True,
    )
    subprocess.run(
        [tools / "mlir-translate", "--mlir-to-llvmir", lowered, "-o", ir],
        check=True,
    )
    subprocess.run(
        [
            tools / "clang",
            "-O2",
            "-Wno-override-module",
            "-fPIC",
            "-shared",
            ir,
            "-L",
            llvm / "lib",
            f"-Wl,-rpath,{llvm / 'lib'}",
            "-lmlir_c_runner_utils",
            "-o",
            so,
        ],
        check=True,
    )
    names = re.findall(
        r'^define [^@]*@"?(_mlir_ciface_[^"(]+)"?\(', ir.read_text(), re.M
    )
    if len(names) != 1:
        raise ValueError("expected one C wrapper for the synchronous entry")
    return names[0]


class Guarded:
    """Honor any ABI promise, otherwise exercise off-DMA-alignment inputs."""

    def __init__(self, array, alignment):
        step = math.lcm(array.itemsize, alignment) // array.itemsize
        # Overallocate virtually, but only initialize the 64-element guard
        # on either side. A large alignment must not touch gigabytes of RAM.
        try:
            self.buf = np.empty(array.size + 128 + 2 * step, dtype=array.dtype)
        except (ValueError, MemoryError, OverflowError) as error:
            raise ValueError(
                f"cannot allocate host input aligned to {alignment} bytes"
            ) from error
        start = 64 + (-self.buf.ctypes.data // array.itemsize - 64) % step
        if (self.buf.ctypes.data + start * array.itemsize) % 32 == 0:
            start += step
        end = start + array.size
        self.head, self.tail = (
            self.buf[start - 64 : start],
            self.buf[end : end + 64],
        )
        self.head.fill(0x5A)
        self.tail.fill(0x5A)
        # An empty NumPy slice can discard its offset and break alignment.
        self.data = np.ndarray(
            array.shape,
            dtype=array.dtype,
            buffer=self.buf,
            offset=start * array.itemsize,
        )
        self.data[:] = array

    def check(self, expected):
        np.testing.assert_array_equal(self.head, 0x5A)
        np.testing.assert_array_equal(self.tail, 0x5A)
        np.testing.assert_array_equal(self.data, expected)


def read_abi(tile, plan):
    # The tile pass preserves the external ABI. Inspect its canonical MLIR
    # once, including for the original matmul with a transpose-B indexing map.
    text = tile.read_text()
    transpose = re.search(r"^\s*%[\w.]+ = memref\.transpose ", text, re.M)
    promised = re.search(
        r"\bcontract\.abi = \{[^}]*\bargs_aligned_bytes = (\d+)", text
    )
    return {
        "strided": plan["nk"] and transpose is None,
        "alignment": int(promised[1]) if promised else 1,
    }


def validate(llvm, mlir, plan, inputs, expected, *, strided, alignment):
    a, b, c = inputs
    raw = [a, b]
    if plan["init"] and not plan["inplace"]:
        raw.append(c)
    raw.append(c if plan["inplace"] else np.full_like(c, 0x5A5A5A5A))
    # Do not load arbitrary compiled kernels in the driver. An otherwise
    # legal alloca may exceed the process stack, and malloc may fail on
    # unusually large local alignments. Keep the diagnostics and the last
    # successfully published artifacts even if the native call faults.
    with tempfile.TemporaryDirectory(prefix="buddy-bdl-host-") as tmp:
        work = Path(tmp)
        name = compile_entry(llvm, mlir, work)
        shapes = [array.shape for array in raw]
        if not expected.size:
            # Unused broadcast inputs can be arbitrarily large. Only the
            # guarded pointers and their logical descriptors are observed.
            raw[:2] = [array[:0, :0] for array in raw[:2]]
        np.savez(work / "arrays.npz", *raw, shapes=shapes, expected=expected)
        worker = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                work,
                name,
                str(int(strided)),
                str(alignment),
            ],
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
            text=True,
            capture_output=True,
        )
        if worker.returncode:
            code = worker.returncode
            reason = f"signal {-code}" if code < 0 else f"exit {code}"
            raise RuntimeError(
                f"native host check failed on {mlir.name} ({reason}). "
                "Check local memory sizes, alignment and stack limits. "
                "Use --no-host to run only the device checks.\n" + worker.stderr
            )
    return {
        "matched": expected.size,
        "guards": True,
        "inputs_unchanged": True,
        "alignment": alignment,
        "distinct_arguments_disjoint": True,
    }


def run_native(work, name, strided, alignment):
    # The driver reports crashes by signal, so a large core dump of the
    # test matrices is unnecessary. The limit applies only to this child.
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with np.load(work / "arrays.npz", allow_pickle=False) as data:
        shapes = data["shapes"].tolist()
        raw = [data[f"arr_{i}"] for i in range(len(shapes))]
        expected = data["expected"]
    buffers = [Guarded(array, alignment) for array in raw]
    views = [buffer.data for buffer in buffers]
    for index, view in enumerate(views):
        if view.ctypes.data % alignment or any(
            np.shares_memory(view, other) for other in views[:index]
        ):
            raise ValueError("host buffers do not satisfy the GEMM entry ABI")
    # NK has two accepted MLIR spellings. A strided KxN argument needs a
    # transposed descriptor, whereas an explicit memref.transpose consumes
    # an ordinary NxK descriptor.
    descriptors = [
        MemRef.view(array, tuple(shapes[i]), strided and i == 1)
        for i, array in enumerate(views)
    ]
    entry = getattr(ct.CDLL(str(work / "host.so")), name)
    entry.argtypes = [ct.POINTER(MemRef)] * len(descriptors)
    entry.restype = None
    entry(*(ct.byref(desc) for desc in descriptors))
    for buffer, original in zip(buffers[:-1], raw[:-1]):
        buffer.check(original)
    buffers[-1].check(expected)


if __name__ == "__main__":
    run_native(
        Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    )
