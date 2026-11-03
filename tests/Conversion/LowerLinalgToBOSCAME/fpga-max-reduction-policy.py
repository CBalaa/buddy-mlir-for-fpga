# RUN: %PYTHON %s | FileCheck %s
"""Reject residual max instructions without assembly rewriting; test policy invalidation."""

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[3] / "examples/FPGA-BOSCAME/tools"
sys.path.insert(0, str(TOOLS))
from check_nr_elf import audit  # noqa: E402
from restrict_fpga_assembly import transform  # noqa: E402


def image(word, mnemonic="vfredmax.vs"):
    names = b"\0.text\0.shstrtab\0"
    section_offset = (68 + len(names) + 7) & ~7
    data = bytearray(section_offset + 3 * 64)
    struct.pack_into(
        "<16sHHIQQQIHHHHHH",
        data,
        0,
        b"\x7fELF\x02\x01\x01" + b"\0" * 9,
        2,
        243,
        1,
        0x80000000,
        0,
        section_offset,
        0,
        64,
        0,
        0,
        64,
        3,
        2,
    )
    struct.pack_into("<I", data, 64, word)
    data[68 : 68 + len(names)] = names
    struct.pack_into(
        "<IIQQQQIIQQ",
        data,
        section_offset + 64,
        1,
        1,
        6,
        0x80000000,
        64,
        4,
        0,
        0,
        4,
        0,
    )
    struct.pack_into(
        "<IIQQQQIIQQ",
        data,
        section_offset + 128,
        7,
        3,
        0,
        0,
        68,
        len(names),
        0,
        0,
        1,
        0,
    )
    dump = (
        "Disassembly of section .text:\n"
        "0000000080000000 <kernel>:\n"
        f"80000000: {word:08x} {mnemonic} v8, v8, v8\n"
    )
    return bytes(data), dump


source = ".text\nvsetivli zero,16,e32,m4,ta,ma\nvfredmax.vs v8,v8,v8\nret\n"
try:
    transform(source, reject_vector_max_reductions=True)
except ValueError as error:
    assert "scalar-f32-max-reductions=true" in str(error), error
else:
    raise AssertionError("production assembly accepted vector max")
assert "vfredmax.vs" in transform(source)
data = '.section .rodata\n.ascii "vfredmax.vs v8,v8,v8"\n'
assert transform(data, reject_vector_max_reductions=True) == data
for spelling in ("vfredmax.vs v8,v8,v8", "label: vfredmax.vs v8,v8,v8"):
    proc = subprocess.run(
        [
            sys.executable,
            TOOLS / "restrict_fpga_assembly.py",
            "--reject-vector-max-reductions",
        ],
        input=".text\n" + spelling + "\n",
        text=True,
        capture_output=True,
    )
    assert proc.returncode and "max reduction reached" in proc.stderr
proc = subprocess.run(
    [
        sys.executable,
        TOOLS / "restrict_fpga_assembly.py",
        "--allow-vector-max-reductions",
    ],
    input=source,
    text=True,
    capture_output=True,
)
assert proc.returncode == 0 and "vfredmax.vs" in proc.stdout, proc.stderr

# Independently check opcode detection for register and mask variations. The
# diagnostic opt-out must apply to max only, independently of ordered add.
for vm in (0, 1):
    for vd, vs2, vs1 in ((8, 8, 8), (24, 8, 8), (31, 0, 16)):
        word = 0x1C001057 | vm << 25 | vs2 << 20 | vs1 << 15 | vd << 7
        elf, dump = image(word)
        report = audit(elf, dump)
        assert report["status"] == "FAIL" and any(
            "vector max reduction is disabled" in x for x in report["errors"]
        ), report
        assert (
            audit(elf, dump, allow_vector_max_reductions=True)["status"]
            == "PASS"
        )
        assert (
            audit(elf, dump, allow_vector_ordered_reductions=True)["status"]
            == "FAIL"
        )
        # A stale decoder/.word must not hide the raw opcode.
        hidden = audit(elf, image(word, ".word")[1])
        assert any(
            "vector max reduction is disabled" in x for x in hidden["errors"]
        )
elf, dump = image(0x0EC81457, "vfredosum.vs")
assert audit(elf, dump, allow_vector_max_reductions=True)["status"] == "FAIL"
assert (
    audit(elf, dump, allow_vector_ordered_reductions=True)["status"] == "PASS"
)
elf, dump = image(0x1A841457, "vfmax.vv")
assert audit(elf, dump)["status"] == "PASS"
print("PASS independent max assembly and raw ELF safeguards")
# CHECK: PASS independent max assembly and raw ELF safeguards


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    (root / "input.mlir").write_text("fixed frontend input\n")
    (root / "rebuild.py").write_text(
        "import json, pathlib, sys\n"
        "p=pathlib.Path('result.json')\n"
        "old=json.loads(p.read_text()) if p.exists() else {'count':0}\n"
        "p.write_text(json.dumps({'count':old['count']+1,'options':sys.argv[1:]}))\n"
    )
    (root / "makefile").write_text(
        ".DEFAULT_GOAL := all\n"
        f"include {TOOLS / 'ordered_reduction_policy.mk'}\n"
        "all: result.json\n"
        "result.json: input.mlir out/.ordered-reduction-policy\n"
        f"\t{sys.executable} rebuild.py $(FPGA_REDUCTION_LOWER_OPTIONS) "
        "$(FPGA_REDUCTION_FILTER_FLAGS) $(FPGA_REDUCTION_AUDIT_FLAGS)\n"
    )

    def make(maximum=0, ordered=0):
        proc = subprocess.run(
            [
                "make",
                "--no-print-directory",
                f"ALLOW_VECTOR_MAX_REDUCTIONS={maximum}",
                f"ALLOW_VECTOR_ORDERED_REDUCTIONS={ordered}",
            ],
            cwd=root,
            text=True,
            capture_output=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return json.loads((root / "result.json").read_text())

    initial = make()
    assert initial["count"] == 1
    assert "scalar-f32-max-reductions=true" in initial["options"]
    assert "scalar-f32-ordered-reductions=true" in initial["options"]
    assert "--reject-vector-max-reductions" in initial["options"]
    assert make() == initial, "unchanged flags rebuilt LLVM"
    diagnostic = make(maximum=1)
    assert diagnostic["count"] == 2
    assert "scalar-f32-max-reductions=false" in diagnostic["options"]
    assert "scalar-f32-ordered-reductions=true" in diagnostic["options"]
    assert diagnostic["options"].count("--allow-vector-max-reductions") == 2
    restored = make()
    assert restored["count"] == 3 and restored["options"] == initial["options"]
    ordered_only = make(ordered=1)
    assert ordered_only["count"] == 4
    assert "scalar-f32-max-reductions=true" in ordered_only["options"]
    assert "scalar-f32-ordered-reductions=false" in ordered_only["options"]
    for bad in ("", "2", "0 1"):
        proc = subprocess.run(
            [
                "make",
                "--no-print-directory",
                f"ALLOW_VECTOR_MAX_REDUCTIONS={bad}",
            ],
            cwd=root,
            text=True,
            capture_output=True,
        )
        assert proc.returncode and "must be 0 or 1" in proc.stderr
print(
    "PASS max policy defaults, independent opt-outs and incremental 0-1-0 rebuild"
)
# CHECK: PASS max policy defaults, independent opt-outs and incremental 0-1-0 rebuild
