# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Exercise Patch15 reference selection without distributing vendor files."""

import hashlib
import sys
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples/BDLv1Mini/tools")
)
import device

with tempfile.TemporaryDirectory() as work:
    root = Path(work)
    host = bytes(4096)
    linker = b".pagetables 0x80030000 : { KEEP(*(.pagetables)) }"
    layout = b"#define BANK0 0x00a00000\n#define PAGE_DDR 0x80030000\n"
    archive = root / "package.zip"
    source = root / "source"
    kernel = source / "layouts/256/kernel"
    for path in device.SOURCES + device.HEADERS:
        item = kernel / path.removeprefix("source/")
        item.parent.mkdir(parents=True, exist_ok=True)
        item.write_bytes(b"")
    (kernel / "layout.h").write_bytes(layout)
    (kernel / "link.ld").write_bytes(linker)
    (source / device.PATCH15_HOST).write_bytes(host)
    (source / "build.sh").write_bytes(b"exit 1")
    with zipfile.ZipFile(archive, "w") as z:
        for path in source.rglob("*"):
            if path.is_file():
                z.write(path, path.relative_to(source))

    try:
        device._runtime(archive, root / "invalid")
    except ValueError as error:
        assert "unrecognized Patch15 Host" in str(error)
    else:
        raise AssertionError("unexpected Host stub accepted")

    with patch.object(
        device, "PATCH15_HOST_SHA", hashlib.sha256(host).hexdigest()
    ):
        for index, package in enumerate((archive, source)):
            dst = root / str(index)
            assert device._runtime(package, dst) == host
            assert (dst / "host.bin").read_bytes() == host
            assert not (dst / "build.sh").exists()
            assert (dst / "source/layout.h").read_bytes() == layout
            script = (dst / "source/link.ld").read_text()
            assert script.index(".host 0x80020000") < script.index(
                ".pagetables"
            )
        assert (kernel / "link.ld").read_bytes() == linker
        (kernel / "link.ld").write_bytes(b".pagetables 0x80020000")
        try:
            device._runtime(source, root / "overlap")
        except ValueError as error:
            assert "linker layout" in str(error)
        else:
            raise AssertionError("Host and page tables overlap")
