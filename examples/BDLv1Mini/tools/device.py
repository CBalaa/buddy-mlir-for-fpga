# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Build and inspect a standalone BDLv1-mini E6 self-test image."""

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import zipfile
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path

from device_trace import verify_rvv_ack, verify_trace

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"
MARCH = "rv64imafdc_zicsr_zifencei_zve32x_zvl256b"
PREFIX = os.environ.get("BDL_CROSS_COMPILE", "riscv64-linux-gnu-")
# Do not invoke Makefiles or package-specific kernels from the source archive.
SOURCES = (
    "source/start.S",
    "source/paging.S",
    "vendor/platform/string.c",
    "vendor/platform/trap.S",
    "vendor/platform/uart.c",
    "vendor/dma/dma_desc.c",
    "vendor/dma/dma_core.c",
    "vendor/dma/dma_platform.c",
    "vendor/dma/dma_riscv.c",
)
HEADERS = (
    "source/layout.h",
    "source/link.ld",
    "vendor/platform/ra_mini.h",
    "vendor/platform/string.h",
    "vendor/platform/uart.h",
    "vendor/dma/dma.h",
    "vendor/dma/dma_internal.h",
)


PATCH15_HOST = "layouts/256/patch14-host-page.bin"
PATCH15_HOST_SHA = (
    "1232785cae9535f59a4eb5e8a5bf42618e44376fa1c63563c75b1c94718c2c43"
)


def _runtime(source, temp):
    # Copy only the shared runtime. Never execute package build scripts or
    # modify an extracted source tree. The Patch15 ZIP uses a nested layout.
    is_dir = source.is_dir()
    with nullcontext(source) if is_dir else zipfile.ZipFile(source) as archive:
        root = archive if is_dir else zipfile.Path(archive)
        patch15 = (root / PATCH15_HOST).is_file()
        for name in SOURCES + HEADERS:
            member = name
            if patch15:
                member = "layouts/256/kernel/" + name.removeprefix("source/")
            if not (root / member).is_file():
                raise ValueError(f"missing reference source: {member}")
            dest = temp / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((root / member).read_bytes())
        if not patch15:
            return None
        host = (root / PATCH15_HOST).read_bytes()
    if hashlib.sha256(host).hexdigest() != PATCH15_HOST_SHA:
        raise ValueError("unrecognized Patch15 Host boot page")
    # Patch15 pins the local SPM window. Preserve the vendor page tables
    # and rebase the generated memory operands in the HAL.
    text = (temp / "source/layout.h").read_text()
    if (
        "#define BANK0 0x00a00000" not in text
        or "#define PAGE_DDR 0x80030000" not in text
    ):
        raise ValueError("unexpected Patch15 paging layout")
    # Keep ELF and BIN identical at the Host reset vector. The linker
    # rejects overlap with device code, BSS or page tables.
    script = temp / "source/link.ld"
    text = script.read_text()
    marker = ".pagetables 0x80030000"
    if text.count(marker) != 1:
        raise ValueError("unexpected Patch15 linker layout")
    script.write_text(
        text.replace(
            marker, ".host 0x80020000 : { KEEP(*(.host)) }\n    " + marker
        )
    )
    (temp / "host.bin").write_bytes(host)
    (temp / "host.S").write_text(
        '.section .host,"ax",@progbits\n.incbin "ref/host.bin"\n'
    )
    return host


def selftest_config(kernel):
    """Validate the generated ABI and guarded board allocation before execution."""
    macros = dict(re.findall(r"^#define\s+BDL_(\w+)\s+(\d+)", kernel, re.M))
    required = [
        "M",
        "N",
        "K",
        "TM",
        "TN",
        "TK",
        "INIT",
        "NK",
        "INPLACE",
        "RELU",
    ]
    if not set(required) <= macros.keys():
        raise ValueError("missing BDL shape or layout macros in kernel.c")
    cfg = {key: int(macros[key]) for key in required}
    m, n, k, tm, tn, tk = (cfg[key] for key in required[:6])
    if (
        tm not in (16, 32, 64)
        or tn not in (16, 32, 64)
        or tk not in (32, 64, 128, 256)
    ):
        raise ValueError("unsupported DMA tile dimensions")

    direct = int(macros.get("DIRECT_CD", 0))
    if direct:
        if (
            direct != 1
            or not cfg["INIT"]
            or cfg["INPLACE"]
            or cfg["RELU"]
            or not 0 < m <= 65536
            or not 0 < n <= 65536
            or m % tm
            or n % tn
            or tn not in (32, 64)
            or not 0 < k <= tk
        ):
            raise ValueError("unsupported direct C/D descriptor geometry")
        cfg["DIRECT_CD"] = direct
    if not m or not n:
        return cfg

    def padded(size, block):
        return (size + block - 1) // block * block

    mp, np, kp = padded(m, tm), padded(n, tn), padded(k, tk)
    sizes = [m * k, n * k, m * n * 4]
    cd_skew = 0 if direct else 4
    skews = [1, 1, cd_skew]
    if not cfg["INPLACE"]:
        sizes.append(m * n * 4)
        skews.append(cd_skew)
    sizes.extend([mp * kp, np * kp, 4 * mp * np, 4 * mp * np])
    cursor = 0x80200000
    for size, skew in zip(sizes, skews + [0] * 4):
        cursor = ((cursor + 64 + 127) & ~127) + skew + size + 64
    if cursor > 0x90000000:
        raise ValueError(
            "raw and packed buffers exceed 254 MiB of self-test DDR"
        )
    return cfg


def _expected_sites(kernel):
    """Static register and event assignments from the translator's HAL ABI."""
    sites = set()
    if "bdl_config();" in kernel:
        sites.update(("config", i) for i in (0, 1, 2, 4))
        sites.update(("set_type", i) for i in range(16))
    for name, reg in re.findall(
        r"bdl_(mload_[abc]|mstore|bind|unbind|m_arrive|wait|clear)\((\d+)",
        kernel,
    ):
        kind = {"mstore": "store_d", "m_arrive": "arrive"}.get(
            name, name.removeprefix("m")
        )
        sites.add((kind, int(reg)))
    for args in re.findall(r"bdl_mma\((\d+), (\d+), (\d+)\)", kernel):
        sites.add(("mma", *map(int, args)))
    for eid in re.findall(r"bdl_dma_[abcd]\(\d+, (\d+),", kernel):
        sites.add(("dma_arrive", int(eid)))
    return sites


def _matrix(word):
    op = word >> 25
    dst = (word >> 7) & 31
    lhs = (word >> 15) & 31
    rhs = (word >> 20) & 31
    if word & 0x7000:
        raise ValueError(f"invalid Ztt funct3 in 0x{word:08x}")
    if op == 0x54:
        if dst >= 24:
            raise ValueError("invalid Ztt load role")
        if dst >= 16:
            return "load_b", dst - 16
        return ("load_a" if dst < 8 else "load_c"), dst
    elif op == 0x56 and 8 <= dst < 16:
        return "store_d", dst
    elif op == 0x4A and 8 <= dst < 16 and lhs < 8 and rhs < 8:
        return "mma", dst, lhs, rhs
    elif op == 0x51 and (
        (dst < 8 and rhs == 3) or (8 <= dst < 16 and rhs == 1)
    ):
        return "set_type", dst
    elif op == 0x6B and dst == 0 and rhs in (0, 1, 2, 4):
        return "config", rhs
    else:
        raise ValueError(f"unexpected Ztt v0.7 word 0x{word:08x}")


def _program(dump):
    body = re.search(r"(?ms)^[0-9a-f]+ <bdl_program>:\n(.*?)(?:\n\n|\Z)", dump)
    if not body:
        raise ValueError("missing bdl_program in device ELF")
    return body[1]


def _rvv_events(kernel):
    return bool(re.search(r"^#define BDL_RVV_EVENTS 1$", kernel, re.M))


def inspect_setup(dump: str, uses_rvv: bool):
    """Check the startup instruction words independently of the microkernel."""
    words = [
        int(bits, 16)
        for bits in re.findall(r"^\s*[0-9a-f]+:\s+([0-9a-f]{8})\s+", dump, re.M)
    ]
    # The queue config writes are volatile and contiguous with csrwi 0x800,0.
    # The compiler may pick any source register to carry the constant zero.
    if not any(
        w & 0xFFF07FFF == 0x00E0000B and v == 0x80005073
        for w, v in zip(words, words[1:])
    ):
        raise ValueError("missing DMA bypass configuration before AME reset")
    if uses_rvv and not any(
        w & 0xFFF07FFF == 0x30002073
        and words[i + 1 : i + 4] == [0x80205073, 0x80305073, 0x8040D073]
        for i, w in enumerate(words)
    ):
        raise ValueError("missing ordered RVV view and LSU completion setup")


def inspect_dump(dump: str, kernel: str) -> dict:
    """Check static issue sites in the ELF, excluding vendor command dispatch."""
    cfg = selftest_config(kernel)
    body = _program(dump)
    code = [
        (int(bits, 16), mnemonic)
        for bits, mnemonic in re.findall(
            r"^\s*[0-9a-f]+:\s+([0-9a-f]{4,8})\s+(\S+)", body, re.M
        )
    ]
    counts = Counter()
    sites = set()

    def record(site):
        counts[site[0]] += 1
        sites.add(site)

    vectors = []
    rvv_events = _rvv_events(kernel)
    query_unbinds = set()
    for i, (word, mnemonic) in enumerate(code):
        if word & 127 == 0x2B:
            record(_matrix(word))
        elif word & 127 == 0x0B:
            form, imm = (word >> 12) & 7, word >> 20
            if rvv_events and form == 2 and imm < 64:
                if i + 2 >= len(code):
                    raise ValueError("truncated v.inquire acknowledgement")
                verify_rvv_ack(word, code[i + 1][0], code[i + 2][0])
                query_unbinds.add(i + 2)
                counts["ack"] += 1
                continue
            if word & 0xF80:
                raise ValueError("DMA or Event requires rd = x0")
            rs1 = (word >> 15) & 31
            if form == 0 and imm >> 6 == 6:
                if (
                    i + 1 == len(code)
                    or code[i + 1][0] & 0xFFF07FFF != 0x0CB0000B
                ):
                    raise ValueError("DMA arrival is not paired with a launch")
                if rs1:
                    raise ValueError("DMA arrival requires rs1 = x0")
                record(("dma_arrive", imm & 63))
            elif form == 0 and imm == 0xCB:
                counts["dma_launch"] += 1
            elif form == 1 and imm % 16 == 0 and imm < 1024:
                if not rs1:
                    raise ValueError("Event control requires rs1 != x0")
                # bdl_unbind emits li rs1,0 (addi or c.li) immediately
                # before the control write. Dynamic replay checks the value.
                zero = i and code[i - 1][0] in (
                    (rs1 << 7) | 0x13,
                    (rs1 << 7) | 0x4001,
                )
                unbind = i in query_unbinds if rvv_events else zero
                record(("unbind" if unbind else "bind", imm // 16))
            elif rvv_events and form == 2 and 128 <= imm < 256:
                kind = "wait" if imm < 192 else "clear"
                if bool(rs1) != (kind == "wait"):
                    raise ValueError(f"invalid rs1 for RVV Event {kind}")
                record((kind, imm & 63))
            elif form == 3 and imm < 256:
                kind = ("inquire", "arrive", "wait", "clear")[imm & 3]
                if rvv_events and kind != "arrive":
                    raise ValueError("RVM consumer in RVV Event mode")
                if bool(rs1) != (kind == "wait"):
                    raise ValueError(f"invalid rs1 for Event {kind}")
                record((kind, imm // 4))
            elif form or imm not in (3, 6, 8, 9):
                raise ValueError(f"unexpected DMA or Event word 0x{word:08x}")
        elif word == 0x81102073:
            if rvv_events:
                raise ValueError("RVM acknowledgement in RVV Event mode")
            counts["ack"] += 1
        elif word == 0x0FF0000F:
            counts["fence"] += 1
        elif mnemonic.startswith("v"):
            vectors.append((mnemonic, word))
            counts[mnemonic] += 1
    if not cfg["M"] or not cfg["N"]:
        if counts:
            raise ValueError("empty output emitted accelerator instructions")
        return dict(counts)
    required = {
        "config",
        "set_type",
        "load_c",
        "store_d",
        "dma_launch",
        "dma_arrive",
        "bind",
        "unbind",
        "wait",
        "clear",
        "ack",
        "arrive",
    }
    if cfg["K"]:
        required.update({"load_a", "load_b", "mma"})
    elif counts["mma"] or counts["load_a"] or counts["load_b"]:
        raise ValueError("empty K emitted a matrix product")
    if required - counts.keys():
        raise ValueError(
            f"missing device instructions {sorted(required - counts.keys())}"
        )
    expected = _expected_sites(kernel)
    if sites != expected:
        raise ValueError(
            f"HAL operand mismatch: missing {sorted(expected - sites)}, "
            f"unexpected {sorted(sites - expected)}"
        )
    if counts["dma_arrive"] != counts["dma_launch"]:
        raise ValueError("DMA launch without arrival")
    # GCC can peel loops or merge identical tails, so static counts need
    # not equal dynamic plan counts. Excess vector instructions, including
    # whole-register stack spills, are forbidden.
    sequence = ["vsetvli", "vle32.v", "vmax.vx", "vse32.v"]
    if cfg["RELU"]:
        if (
            not vectors
            or [name for name, _ in vectors] != sequence * counts["vsetvli"]
            or not counts["fence"]
        ):
            raise ValueError("invalid RVV ReLU sequence or vector spill")
        if "e32,m1" not in body or "v8,v8,zero" not in body:
            raise ValueError(
                "RVV ReLU requires e32, m1 and signed max with zero"
            )
        for i in range(0, len(vectors), 4):
            # Mask only compiler-allocated scalar operands. Both memory
            # instructions must use v8 and the same scalar base register.
            vl, load, vmax, store = (word for _, word in vectors[i : i + 4])
            if (
                vl & 0xFFF0707F != 0x0D007057
                or load & 0xFFF07FFF != 0x02006407
                or vmax != 0x1E804457
                or store != load | 0x20
            ):
                raise ValueError("invalid RVV ReLU machine operands")
    elif vectors:
        raise ValueError("unexpected vector instructions in plain GEMM")
    return dict(sorted(counts.items()))


@contextmanager
def bin_interpreter(enabled):
    """Build one native interpreter shared by all requested BIN checks."""
    if not enabled:
        yield None
        return
    with tempfile.TemporaryDirectory(prefix="bdl-interpreter-") as tmp:
        exe = Path(tmp) / "replay"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                Path(__file__).with_name("replay.cpp"),
                "-o",
                exe,
            ],
            check=True,
        )
        yield exe


DEFAULT_UART_CLOCK = 20_275_200
BAUD = 115_200


def uart_divisor(clock_hz):
    divisor, remainder = divmod(clock_hz, 16 * BAUD)
    if remainder or not 1 <= divisor <= 0xFFFF:
        raise ValueError(
            "UART clock must yield a 16-bit integer divisor for 115200 baud"
        )
    return divisor


def add_uart_option(parser):
    parser.add_argument(
        "--uart-clock-hz",
        type=int,
        default=None,
        help="UART clock in Hz (default: 18432000 for Patch15, 20275200 otherwise)",
    )


def check_bin(exe, image, plan, clock_hz=DEFAULT_UART_CLOCK):
    # The interpreter sees only the binary. Check counts independently
    # against the compiler's chosen decomposition, including the input
    # reused along the inner grid axis (B for NM, A for MN).
    report = json.loads(subprocess.check_output([exe, image], text=True))
    mt, nt, panels = (
        (plan[d] + plan["t" + d] - 1) // plan["t" + d] for d in "mnk"
    )
    tiles = mt * nt
    stripes = nt if plan.get("order", "nm") == "nm" else mt
    shared = stripes if plan["resident"] and tiles else tiles
    # A pinned first row of A is loaded once across all N stripes.
    inputs = tiles + shared - (stripes - 1 if plan.get("pin_first_a") else 0)
    expected = {
        "matched": plan["m"] * plan["n"],
        "guards": True,
        "uart_divisor": uart_divisor(clock_hz),
        "mma": plan["stats"]["mma"],
        "dma": tiles * 2 + inputs * panels,
        "rvv": tiles * plan["tm"] * plan["tn"] // 8 if plan["relu"] else 0,
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(
                f"BIN replay expected {key}={value}, got {report.get(key)}"
            )
    return report


def build(
    out: Path,
    source: Path,
    *,
    static_only=False,
    replay=None,
    uart_clock_hz=None,
) -> dict:
    """Cross-compile kernel.c with a ZIP or extracted reference package."""
    out, source = Path(out).resolve(), Path(source).resolve()
    kernel = (out / "kernel.c").read_text()
    config = selftest_config(kernel)
    with tempfile.TemporaryDirectory(prefix="buddy-bdl-") as work:
        temp = Path(work)
        ref = temp / "ref"
        host = _runtime(source, ref)
        if uart_clock_hz is None:
            uart_clock_hz = 18_432_000 if host else DEFAULT_UART_CLOCK
        uart_divisor(uart_clock_hz)
        spm_base = 0xA00000 if host else 0x10000000
        opts = [
            # Keep deterministic assembler object names in the ELF symbol
            # table. All intermediates stay inside this private build tree.
            "-save-temps=obj",
            f"-march={MARCH}",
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
            f"-I{RUNTIME}",
            f"-I{out}",
            f"-I{ref}/vendor/platform",
            f"-I{ref}/vendor/dma",
            # Supply the vendor layout macros needed by paging.S. The
            # actual GEMM dimensions come from the generated kernel.c.
            *(["-DBDL_PATCH15"] if host else []),
            "-DSCALE_INT8",
            "-DSCALE_N=512",
            f"-DRA_CLOCK_HZ={uart_clock_hz}ULL",
            f"-DRA_BAUD={BAUD}",
        ]
        subprocess.run(
            [
                PREFIX + "gcc",
                *opts,
                "-T",
                ref / "source/link.ld",
                "-o",
                "kernel.elf",
                RUNTIME / "selftest.c",
                *(ref / name for name in SOURCES),
                *([ref / "host.S"] if host else []),
                "-lgcc",
            ],
            cwd=temp,
            check=True,
        )
        elf = (temp / "kernel.elf").read_bytes()
        if (
            elf[:6] != b"\x7fELF\x02\x01"
            or struct.unpack_from("<H", elf, 18)[0] != 243
            or struct.unpack_from("<Q", elf, 24)[0] != 0x80000000
        ):
            raise ValueError("expected a little-endian RV64 ELF at 0x80000000")
        dump = subprocess.check_output(
            [PREFIX + "objdump", "-d", "kernel.elf"], cwd=temp, text=True
        )
        (temp / "kernel.dump").write_text(dump)
        # Zero-output entries return without touching the engines.
        if config["M"] and config["N"]:
            inspect_setup(dump, config["RELU"] or _rvv_events(kernel))
        counts = inspect_dump(dump, kernel)
        traced = None
        plan = None
        if not static_only and (out / "plan.json").is_file():
            plan = json.loads((out / "plan.json").read_text())
            consumer = "rvv" if _rvv_events(kernel) else "rvm"
            if plan.get("event_consumer", "rvm") != consumer:
                raise ValueError(
                    "kernel.c Event consumer differs from plan.json"
                )
            if plan.get("direct_cd", False) != config.get("DIRECT_CD", 0):
                raise ValueError("kernel.c C/D layout differs from plan.json")
            if any(plan.get(key.lower()) != val for key, val in config.items()):
                raise ValueError(
                    "kernel.c dimensions or ABI differ from plan.json"
                )
            traced = verify_trace(_program(dump), plan, spm_base=spm_base)
        subprocess.run(
            [PREFIX + "objcopy", "-O", "binary", "kernel.elf", "kernel.bin"],
            cwd=temp,
            check=True,
        )
        if host and (temp / "kernel.bin").read_bytes()[0x20000:0x21000] != host:
            raise ValueError("missing Patch15 Host boot page")
        replay_result = None
        if replay is not None:
            if plan is None:
                raise ValueError("BIN replay needs a dynamically checked plan")
            replay_result = check_bin(
                replay, temp / "kernel.bin", plan, uart_clock_hz
            )
        for name in ("kernel.elf", "kernel.bin", "kernel.dump"):
            shutil.copyfile(temp / name, out / name)
    return {
        "march": MARCH,
        "host_page_sha256": PATCH15_HOST_SHA if host else None,
        "uart_clock_hz": uart_clock_hz,
        "spm_base": spm_base,
        "entry": "0x80000000",
        "bin_bytes": (out / "kernel.bin").stat().st_size,
        "static_instructions": counts,
        "dynamic_issues_checked": traced,
        "bin_replay": replay_result,
        "board_run": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="directory with kernel.c"
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="reference source ZIP or directory",
    )
    parser.add_argument(
        "--static-only",
        action="store_true",
        help="skip scalar control flow replay on unsupported toolchains",
    )
    add_uart_option(parser)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                args.out,
                args.source,
                static_only=args.static_only,
                uart_clock_hz=args.uart_clock_hz,
            ),
            indent=2,
        )
    )
