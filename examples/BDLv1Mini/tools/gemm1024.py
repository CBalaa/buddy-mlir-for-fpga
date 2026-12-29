#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Compare the official #49333 and generated GEMMs on Patch18 SystemC Fast."""

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

import device
import numpy as np

N = 1024
CELLS = N * N
DDR = 0x80000000
ADDR = {
    "A": 0x80200000,
    "B": 0x80300000,
    "C": 0x80400000,
    "D": 0x80C00100,
    "WARM": 0x81200100,
}
GUARD = 256
OFFICIAL = "136486a25f8ce7e1c5be48550a87503aeb1f84817124d997afafd1cc2f067de6"
TIMED = "d92c0f368fd5644c440baf680d479427816cfecc62fb1a17a7292e38ba2d11a2"
FIXTURE = "a527ce34253c009dc9ba24727232f47434ab66ee2c4a3ef2ce9764449b77911d"
BASELINE = "ab2742ef8ad6c09c3d29f482179b4020ee6b14077f4b07a85af06f94972b9d16"
DONE = re.compile(rb"(?m)^BDL DONE cycles=0x([0-9a-fA-F]+)\r?\n")
ERROR = re.compile(
    rb"DDR_\w+_ERROR|UART_(?:RX|TX)_OVERFLOW|\berrors=[1-9]|%Error|Fatal:|Error: \("
    rb"|BDL (?:FAIL|TRAP|mismatch)"
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def fixture(archive):
    """Recreate the PCG64 inputs and independently check the 24-bit deltas."""
    with zipfile.ZipFile(archive) as z:
        raw = z.read("int8-int32/1024/input.raw")
    if sha(raw) != FIXTURE:
        raise ValueError("expected #49333 INT8 fixture")

    def words(state, count):
        pcg = np.random.PCG64(0)
        params = pcg.state
        params["state"] = {
            "state": state,
            "inc": 0xE3157BDBCB60DD6F7865A5A05F9086F9,
        }
        pcg.state = params
        return pcg.random_raw(count // 2).astype("<u8").view("<u4")

    ab = words(0xFFA39CFCB7830E6FE3E112B8C400D5AF, 2 * CELLS)
    a, b = (ab >> 24).astype(np.int8).reshape(2, N, N)
    c = (
        words(0xF2FA7E754A2B80AD13656EDB04B0D5AF, CELLS)
        .view("<i4")
        .reshape(N, N)
    )
    c[0, 0] = -1
    lo, mid, hi = (
        np.frombuffer(raw, np.uint8).reshape(N, N, 3).astype(np.int32).T
    )
    delta = (lo | (mid << 8) | (hi << 16)).T - 0x800000
    exact = a.astype(np.int64) @ b.astype(np.int64).T + c
    d = exact.astype("<i4")
    np.testing.assert_array_equal(d, c + delta)
    return {"A": a, "B": b, "C": c, "D": d}, int(np.count_nonzero(exact != d))


def encode(arrays, cfg):
    if cfg is None:
        return {name: x.tobytes() for name, x in arrays.items()}

    def pack(x, h, w):
        return x.reshape(N // h, h, N // w, w).transpose(0, 2, 1, 3).tobytes()

    tm, tn, tk = (cfg[k] for k in ("TM", "TN", "TK"))
    result = {"A": pack(arrays["A"], tm, tk), "B": pack(arrays["B"], tn, tk)}
    for name in ("C", "D"):
        x = arrays[name]
        result[name] = x.tobytes() if cfg.get("DIRECT_CD") else pack(x, tm, tn)
    return result


def image(kernel, data):
    if len(kernel) > ADDR["A"] - DDR:
        raise ValueError("kernel overlaps fixture")
    result = bytearray(ADDR["WARM"] - DDR + 4 * CELLS + GUARD)
    result[: len(kernel)] = kernel
    for name in "ABC":
        pos = ADDR[name] - DDR
        result[pos : pos + len(data[name])] = data[name]
    for name, poison in (("D", 0xA5), ("WARM", 0x5A)):
        pos = ADDR[name] - DDR
        end = pos + 4 * CELLS
        result[pos - GUARD : pos] = bytes(range(GUARD))
        result[pos:end] = bytes([poison]) * (4 * CELLS)
        result[end : end + GUARD] = bytes(reversed(range(GUARD)))
    return result


def build(args, out, runtime):
    ref = out / "ref"
    if not device._runtime(args.reference, ref):
        raise ValueError("requires the dual-core Patch15 runtime package")
    for name in ("board.h", "bdl.h", "tiles.h"):
        shutil.copyfile(runtime / name, out / name)
    extra = []
    cfg = None
    metadata = {}
    if args.variant == "official":
        # Link the self-contained function at its original address. Its
        # mcycle pair, call, status checks and return all stay byte-identical.
        case = args.original.read_bytes()[0x1FA:0x25AE]
        if sha(case) != OFFICIAL:
            raise ValueError("unrecognized #49333 case_invoke")
        (out / "case.bin").write_bytes(case)
        (out / "case.S").write_text(
            '.section .official,"ax",@progbits\n.global case_invoke\n'
            'case_invoke:\n.incbin "case.bin"\n'
        )
        script = ref / "source/link.ld"
        marker = "KEEP(*(.text.start))"
        script.write_text(
            script.read_text().replace(
                marker, marker + " . = 0x1fa; KEEP(*(.official))"
            )
        )
        extra = ["-DOFFICIAL", "-Wno-unused-function", "case.S"]
        metadata["original_sha256"] = sha(args.original.read_bytes())
    else:
        for name in ("kernel.c", "plan.json"):
            shutil.copyfile(args.generated / name, out / name)
        kernel = (out / "kernel.c").read_text()
        plan = json.loads((out / "plan.json").read_text())
        cfg = device.selftest_config(kernel)
        if any(plan.get(k.lower()) != v for k, v in cfg.items()):
            raise ValueError("plan/kernel ABI mismatch")
        metadata["kernel_c_sha256"] = sha(kernel.encode())
        metadata["plan_sha256"] = sha((out / "plan.json").read_bytes())
        if (
            args.variant == "baseline"
            and metadata["kernel_c_sha256"] != BASELINE
        ):
            raise ValueError("expected frozen e4fe24cb baseline kernel")
    shutil.copyfile(Path(__file__).with_suffix(".c"), out / "gemm1024.c")
    prefix = str(args.sim / "toolchain/bdl-")
    command = [
        prefix + "gcc",
        f"-march={device.MARCH}",
        "-mabi=lp64d",
        "-mcmodel=medany",
        "-mno-relax",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-type-limits",
        "-ffreestanding",
        "-fno-builtin",
        "-fno-tree-vectorize",
        "-fno-stack-protector",
        "-fno-asynchronous-unwind-tables",
        "-ffunction-sections",
        "-fdata-sections",
        "-msmall-data-limit=0",
        "-fno-pie",
        "-nostdlib",
        "-static",
        "-Wl,--gc-sections,--build-id=none,--no-relax",
        "-I.",
        "-Iref/vendor/platform",
        "-Iref/vendor/dma",
        "-DBDL_PATCH15",
        "-DBDL_EXTERNAL_TIMER",
        "-DSCALE_INT8",
        "-DSCALE_N=512",
        f"-DRA_CLOCK_HZ={device.DEFAULT_UART_CLOCK}ULL",
        f"-DRA_BAUD={device.BAUD}",
        *(f"-DADDR_{k}={v:#x}UL" for k, v in ADDR.items()),
        "-T",
        "ref/source/link.ld",
        "-o",
        "kernel.elf",
        "gemm1024.c",
        *extra,
        *("ref/" + name for name in device.SOURCES),
        "ref/host.S",
        "-lgcc",
    ]
    subprocess.run(command, check=True, cwd=out)
    dump = subprocess.check_output(
        [prefix + "objdump", "-d", "kernel.elf"], cwd=out, text=True
    )
    (out / "kernel.dump").write_text(dump)
    subprocess.run(
        [prefix + "objcopy", "-O", "binary", "kernel.elf", "kernel.bin"],
        cwd=out,
        check=True,
    )
    binary = (out / "kernel.bin").read_bytes()
    if sha(binary[0x20000:0x21000]) != device.PATCH15_HOST_SHA:
        raise ValueError("unexpected boot page")
    if cfg is None:
        if (
            sha(binary[0x1FA:0x25AE]) != OFFICIAL
            or sha(binary[0x20A:0x25AE]) != TIMED
        ):
            raise ValueError("official kernel changed at link time")
        metadata["timed_sha256"] = TIMED
        metadata["timing_pc"] = [0x8000020A, 0x8000020E]
        # The wrapper enables RVV but the linked official kernel has its
        # own DMA configuration. Check only the wrapper's RVV setup.
        metadata["mem_completion_mode"] = device.inspect_setup(
            dump, True, check_dma=False
        )
    else:
        # The full-call timer in case_invoke must be the only mcycle pair.
        bounds = re.findall(
            r"^\s*([0-9a-f]+):\s+[0-9a-f]+\s+csrr\s+\w+,mcycle\b", dump, re.M
        )
        if len(bounds) != 2:
            raise ValueError("expected only a full-call mcycle timer")
        metadata["timing_pc"] = [int(bounds[0], 16) + 4, int(bounds[1], 16)]
        metadata["mem_completion_mode"] = device.inspect_kernel_setup(
            dump, kernel, cfg, plan
        )
        metadata["static_sites"] = device.inspect_dump(dump, kernel)
        metadata["dynamic_issues_checked"] = device.verify_trace(
            device._program(dump), plan, spm_base=0xA00000
        )
    metadata.update(
        command=command, kernel_sha256=sha(binary), layout=cfg or "row-major"
    )
    return binary, cfg, metadata


def receive(conn, count):
    buf = bytearray()
    while len(buf) < count:
        part = conn.recv(count - len(buf))
        if not part:
            raise EOFError("short SystemC response")
        buf.extend(part)
    return buf


def read_ddr(control, addr, count):
    # sc-fast accepts one H2SC request per AF_UNIX connection. Its read
    # request includes a payload-sized dummy buffer, just like a write.
    data = bytearray()
    while len(data) < count:
        n = min(65536, count - len(data))
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(30)
            conn.connect(str(control))
            conn.sendall(
                struct.pack("<4sIQI", b"H2SC", 1, addr + len(data), n)
                + bytes(n)
            )
            status, cycle = struct.unpack("<iQ", receive(conn, 12))
            if status:
                raise ValueError(
                    f"DDR read rejected at {cycle} with status {status}"
                )
            data.extend(receive(conn, n))
    return data


def verify(data, expected):
    if len(data) != len(expected) + 2 * GUARD:
        raise ValueError("incomplete output")
    if data[:GUARD] != bytes(range(GUARD)) or data[-GUARD:] != bytes(
        reversed(range(GUARD))
    ):
        raise ValueError("corrupt output guard")
    output = data[GUARD:-GUARD]
    if output != expected:
        wrong = np.flatnonzero(
            np.frombuffer(output, "<i4") != np.frombuffer(expected, "<i4")
        )
        raise ValueError(
            f"{len(wrong)} wrong elements, first at physical offset {wrong[0]}"
        )
    return {"matched": len(output) // 4, "guards": True, "sha256": sha(output)}


def status(out):
    uart = (out / "uart.log").read_bytes()
    for data in (
        uart,
        (out / "sc.out").read_bytes(),
        (out / "sc.log").read_bytes(),
    ):
        match = ERROR.search(data)
        if match:
            raise ValueError(
                data[match.start() :].splitlines()[0].decode(errors="replace")
            )
    done = DONE.findall(uart)
    if done:
        cycles = int(done[0], 16)
        if (
            len(done) != 1
            or not cycles
            or uart.splitlines().count(b"BDL BOOT") != 1
        ):
            raise ValueError("expected one boot and one valid timing result")
        return cycles
    return None


def run(args, out, expected, result):
    sim = args.sim / "patch18-fast"
    start = time.monotonic()
    uart = out / "uart.log"
    uart.touch()
    # A short private path also works when the evidence directory is deep.
    with (
        tempfile.TemporaryDirectory(prefix="bdl-sc-") as work,
        (out / "sc.out").open("wb") as stdout,
        (out / "sc.log").open("wb") as stderr,
    ):
        control = Path(work) / "control.sock"
        ram = Path(work) / "ddr"
        with ram.open("xb") as stream:
            stream.truncate(4 << 30)
        env = {k: v for k, v in os.environ.items() if not k.startswith("HL28_")}
        env.update(FAST_RAM=str(ram), LD_LIBRARY_PATH=str(sim / "lib"))
        if args.capture_prefix:
            # SystemC starts on the first matching PC, i.e. the warmup.
            begin, end = result["timing_pc"]
            env.update(
                HL28_CAPTURE_FILE=str(out / "operator.csv"),
                HL28_CAPTURE_BEGIN_PC=hex(begin),
                HL28_CAPTURE_END_PC=hex(end),
                HL28_CAPTURE_MAX_CYCLES=str(args.capture_prefix),
            )
        cmd = [
            str(sim / "sc-fast"),
            "--image",
            str(out / "image.bin"),
            "--uart-log",
            str(uart),
            "--socket",
            str(control),
            "--max-cycles",
            str(args.max_cycles),
        ]
        result.update(command=cmd, timeout_s=args.timeout, started=time.time())
        save(out / "run.json", result)
        proc = subprocess.Popen(
            cmd,
            env=env,
            cwd=sim,
            stdout=stdout,
            stderr=stderr,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        print(f"Started {args.variant} PID {proc.pid} in {out}", flush=True)
        try:
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"sc-fast exited before readback with {proc.returncode}"
                    )
                if time.monotonic() - start > args.timeout:
                    raise TimeoutError("SystemC timeout")
                cycles = status(out)
                if cycles is not None:
                    break
                time.sleep(0.5)
            result["cycles"] = cycles
            for key in ("WARM", "D"):
                data = read_ddr(
                    control, ADDR[key] - GUARD, len(expected) + 2 * GUARD
                )
                (out / f"{key}.bin").write_bytes(data)
                result[key] = verify(data, expected)
            if proc.poll() is not None:
                raise RuntimeError("sc-fast exited during readback")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            result.update(
                returncode=proc.returncode, elapsed_s=time.monotonic() - start
            )
    status(out)
    result["pass"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=("official", "baseline", "candidate"),
        required=True,
    )
    parser.add_argument("--sim", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--generated", type=Path)
    parser.add_argument("--runtime", type=Path, default=device.RUNTIME)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-cycles", type=int, default=12_000_000)
    parser.add_argument("--timeout", type=int, default=14400)
    parser.add_argument(
        "--capture-prefix",
        type=int,
        default=0,
        help="passive SystemC capture of first 1 to 1000000 warmup cycles",
    )
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    if args.variant == "official" and not args.original:
        parser.error("official requires --original BIN")
    if args.variant != "official" and not args.generated:
        parser.error("Buddy variants require --generated directory")
    if args.max_cycles <= 0 or args.timeout <= 0:
        parser.error("limits must be positive")
    if not 0 <= args.capture_prefix <= 1_000_000:
        parser.error("capture must be at most 1000000 cycles")
    args.sim = args.sim.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sim = args.sim / "patch18-fast"
    lock = json.loads((sim / "hardware-lock.json").read_text())
    if (
        lock["hardware_tag"] != "ra-hl28-patch18"
        or lock["clock_hz"] != device.DEFAULT_UART_CLOCK
    ):
        raise ValueError("unexpected simulation target")
    arrays, wrapped = fixture(args.fixture)
    binary, cfg, metadata = build(args, out, args.runtime)
    data = encode(arrays, cfg)
    ddr = image(binary, data)
    (out / "image.bin").write_bytes(ddr)
    metadata.update(
        image_sha256=sha(ddr),
        ADDR=ADDR,
        layout_hashes={k: sha(v) for k, v in data.items()},
        runtime_sha256={
            k: sha((out / k).read_bytes())
            for k in ("board.h", "bdl.h", "tiles.h", "gemm1024.c")
        },
    )
    save(out / "build.json", metadata)
    if args.build_only:
        return
    result = {
        "pass": False,
        "variant": args.variant,
        "hardware_lock": lock,
        "model_sha256": sha((sim / "sc-fast").read_bytes()),
        "image_sha256": sha(ddr),
        "kernel_sha256": sha(binary),
        "fixture_sha256": FIXTURE,
        "logical_sha256": {k: sha(v.tobytes()) for k, v in arrays.items()},
        "wrapped": wrapped,
        "timing_pc": metadata["timing_pc"],
        "mem_completion_mode": metadata["mem_completion_mode"],
        "warmup_capture_cycles": args.capture_prefix,
        "timer": "mcycle around full call including setup, DMA, compute, fence and status",
        "board_run": False,
    }
    try:
        run(args, out, data["D"], result)
    except BaseException as exc:
        result["reason"] = str(exc)
        raise
    finally:
        save(out / "result.json", result)
    print(
        f"PASS {args.variant} cycles={result['cycles']} matched={CELLS} guards=pass"
    )


if __name__ == "__main__":
    main()
