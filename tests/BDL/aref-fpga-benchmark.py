# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Exercise the FPGA API runner entirely with local synthetic evidence."""

import base64
import json
import os
import shutil
import sys
import tempfile
from argparse import Namespace
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools")
)
import aref_fpga_benchmark as bench

raises = TestCase().assertRaises
hardware = {"release": "test-release", "commit": "test-commit", "clockHz": 100}
check = {"matched": 4, "guards": True, "inputs_unchanged": True}


def build(path, variant):
    path.mkdir(parents=True)
    (path / "kernel.input.mlir").write_text("same input")
    (path / "kernel.c").write_text(variant)
    (path / "kernel.bin").write_text(variant)
    val = {
        "matched": 4,
        "plan": {
            "m": 2,
            "n": 2,
            "k": 3,
            "nk": False,
            "init": True,
            "inplace": True,
            "relu": False,
        },
        "aref_replay": check,
        "plan_matches_emitted_program": True,
        "simulations_by_queue_limit": {"1": {}},
        "generated_c": check,
        "host": {"input": check, "tile": check, "contract": check},
        "device": {
            "uart_clock_hz": 100,
            "spm_base": 16,
            "march": "test-arch",
            "host_page_sha256": "same runtime",
            "bin_replay": check,
        },
        "seed": 42,
        "reference": "signed i64 low 32 bits",
        "result_sha256": "same result",
        "toolchain": {"reference_sha256": "same package"},
        "options": {
            "tile_m": 2,
            "tile_n": 2,
            "tile_k": 3,
            "panel_k": 3,
            "mode": "serial",
            "aref": {"pipeline": "serial"},
        },
        "artifacts": {file.name: bench.digest(file) for file in path.iterdir()},
    }
    bench.write_json(path / "validation.json", val)
    return val


class FakeClient:
    order = []
    records = {}
    timeout_after_post = False
    timeout_polls = 0

    def __init__(self, endpoint, timeout):
        self.endpoint = endpoint

    def jobs(self, query):
        return {
            "workerBoards": [
                {
                    "id": "test-board",
                    "online": True,
                    "held": False,
                    "hardware": hardware,
                }
            ]
        }

    def find(self, query, field):
        if self.timeout_polls and field == "id":
            self.timeout_polls -= 1
            raise TimeoutError("temporary GET timeout")
        return next(
            (job for job in self.records.values() if job[field] == query), None
        )

    def request(self, suffix, data=None):
        if data is not None:
            assert suffix == "/browser"
            image = base64.b64decode(data["bin"])
            self.order.append(image.decode())
            index = len(self.order)
            job_id = f"{index:024x}"
            cycles = [101, 91, 103, 89][index - 1]
            self.records[job_id] = {
                "id": job_id,
                "seq": index,
                "name": data["name"],
                "status": "completed",
                "board": "test-board",
                "submitter": data["submitter"],
                "hardware": hardware,
                "mode": "uhd",
                "requestedMode": "uhd",
                "serialSeconds": 60,
                "serialExported": True,
                "waveformExported": False,
                "depth": 32768,
                "requestedBoard": "test-board",
                "liveSerial": False,
                "hasUart": True,
                "hasBin": True,
                "cycles": cycles,
                "image": image.decode(),
            }
            if self.timeout_after_post:
                raise TimeoutError("POST accepted but response lost")
            return json.dumps(self.records[job_id]).encode()
        job_id, kind = suffix.strip("/").split("/")
        job = self.records[job_id]
        if kind == "bin":
            return job["image"].encode()
        assert kind == "uart"
        return (
            f"BDL BOOT\r\nBDL PASS matched=4 guards=pass cycles=0x{job['cycles']:x}\r\n"
            "[UART archive: terminal report not confirmed; output may be incomplete]\n"
        ).encode()


with (
    tempfile.TemporaryDirectory() as tmp,
    patch.object(bench, "Client", FakeClient),
):
    root = Path(tmp)
    args = Namespace(
        baseline_root=root / "a",
        candidate_root=root / "b",
        output=root / "out",
        endpoint="http://test.invalid",
        submitter="testperson",
        board="test-board",
        release=hardware["release"],
        hardware_commit=hardware["commit"],
        clock_hz=100,
        http_timeout=1,
        poll_seconds=0.001,
        job_timeout=1,
        cases=["serial"],
    )
    build(args.baseline_root / "serial", "A")
    candidate = args.candidate_root / "serial"
    validation = build(candidate, "B")
    FakeClient.timeout_after_post = True
    FakeClient.timeout_polls = 1
    result = bench.benchmark(args)
    assert FakeClient.order == ["A", "B", "A", "B"]
    row = result["cases"]["serial"]
    assert row["stable_improvement"]
    assert row["cycles"] == {"baseline": [101, 103], "candidate": [91, 89]}
    assert row["paired_delta_cycles"] == [-10, -14]
    assert not bench.summarize(
        row["cycles"], {"baseline": "same", "candidate": "same"}
    )["stable_improvement"]
    assert not bench.summarize(
        {"baseline": [101, 111], "candidate": [99, 100]}, row["kernel_sha256"]
    )["stable_improvement"]
    assert bench.benchmark(args) == result
    assert FakeClient.order == ["A", "B", "A", "B"]
    sample = args.output / "serial" / "01-baseline"
    request = bench.read_json(sample / "request.json")
    summary = bench.read_json(sample / "summary.json")
    assert summary["warnings"]
    assert "bin" not in request
    assert "post_error" in (sample / "history.jsonl").read_text()
    uart = sample / "uart.txt"
    original = uart.read_bytes()
    for bad in (
        original.replace(b"matched=4", b"matched=3"),
        original.replace(b"guards=pass", b"guards=fail"),
        original.replace(b"cycles=0x65", b"cycles=0x0"),
        original + original.splitlines(keepends=True)[1],
        original.replace(b"BDL PASS", b"BDL PASS incomplete\nBDL PASS"),
        original + b"BDL FAIL\n",
        original.replace(b"\r\n[UART", b"[UART"),
        original + b"BDL BOOT\n",
        original.splitlines(keepends=True)[1] + b"BDL BOOT\r\n",
    ):
        uart.write_bytes(bad)
        with raises(ValueError):
            bench.validate_sample(sample, request, hardware)
    uart.write_bytes(original)
    archived = sample / "archived.bin"
    archived.write_text("stale")
    with raises(ValueError):
        bench.validate_sample(sample, request, hardware)
    archived.write_text("A")
    job = bench.read_json(sample / "job.json")
    for key, value in (
        ("hardware", {}),
        ("board", "other"),
        ("status", "failed"),
        ("name", "other"),
        ("error", "failed"),
        ("seq", 0),
        ("seq", True),
        ("mode", "ppmu"),
        ("requestedMode", "ppmu"),
        ("serialSeconds", 30),
        ("serialExported", False),
        ("waveformExported", True),
        ("depth", 123),
        ("requestedBoard", "other"),
        ("liveSerial", True),
    ):
        bench.write_json(sample / "job.json", {**job, key: value})
        with raises(ValueError):
            bench.validate_sample(sample, request, hardware)
    bench.write_json(sample / "job.json", job)
    bench.write_json(sample / "summary.json", {**summary, "cycles": 999})
    with raises(ValueError):
        bench.benchmark(args)
    bench.write_json(sample / "summary.json", summary)

    # A copied completed directory must never count as another measurement.
    third = args.output / "serial/03-baseline"
    backup = args.output / "third-backup"
    third.rename(backup)
    try:
        shutil.copytree(sample, third)
        with raises(ValueError) as caught:
            bench.benchmark(args)
        assert "distinct jobs" in str(caught.exception)
    finally:
        shutil.rmtree(third)
        backup.rename(third)
    # Distinct IDs still need increasing service sequence numbers.
    third_job = bench.read_json(third / "job.json")
    third_summary = bench.read_json(third / "summary.json")
    bench.write_json(third / "job.json", {**third_job, "seq": 1})
    bench.write_json(third / "summary.json", {**third_summary, "job_seq": 1})
    try:
        with raises(ValueError) as caught:
            bench.benchmark(args)
        assert "increasing sequence" in str(caught.exception)
    finally:
        bench.write_json(third / "job.json", third_job)
        bench.write_json(third / "summary.json", third_summary)

    roots = {"baseline": args.baseline_root, "candidate": args.candidate_root}
    for key, value in (("result_sha256", "different output"), ("seed", 7)):
        bench.write_json(
            candidate / "validation.json", {**validation, key: value}
        )
        with raises(ValueError):
            bench.preflight(roots, "serial", hardware)
    bench.write_json(candidate / "validation.json", validation)
    (candidate / "kernel.c").write_text("stale")
    with raises(ValueError):
        bench.preflight(roots, "serial", hardware)
    (candidate / "kernel.c").write_text("B")

    # A saved request is an ambiguous prior POST until the archive resolves it.
    # An absent archive match must never cause a duplicate submission.
    missing = args.output / "serial" / "missing"
    missing.mkdir()
    bench.write_json(
        missing / "request.json", {**request, "name": "missing-name"}
    )
    count = len(FakeClient.order)
    with raises(ValueError):
        bench.sample(
            FakeClient("http://test.invalid", 1),
            args,
            missing,
            args.baseline_root / "serial/kernel.bin",
            request,
            hardware,
        )
    assert len(FakeClient.order) == count
    # Recovery can adopt a previously accepted job by its original unique name.
    recovered = args.output / "serial" / "recovered"
    recovered.mkdir()
    bench.write_json(recovered / "request.json", request)
    recovered_result = bench.sample(
        FakeClient("http://test.invalid", 1),
        args,
        recovered,
        args.baseline_root / "serial/kernel.bin",
        request,
        hardware,
    )
    assert recovered_result == summary
    assert len(FakeClient.order) == count
    # Re-read the saved expected count against the actual workload.
    bench.write_json(
        recovered / "request.json", {**request, "expected_matched": 5}
    )
    with raises(ValueError):
        bench.sample(
            FakeClient("http://test.invalid", 1),
            args,
            recovered,
            args.baseline_root / "serial/kernel.bin",
            request,
            hardware,
        )

    # Replacing a generated artifact together with its validation record is
    # rejected even when the upload fails and the numerical identity stays equal.
    original_output = args.output
    args.output = root / "changed-during-failure"
    source = args.baseline_root / "serial"
    original_validation = (source / "validation.json").read_bytes()
    original_c = (source / "kernel.c").read_bytes()

    def failed_upload(self, suffix, data=None):
        assert suffix == "/browser" and data is not None
        (source / "kernel.c").write_text("replacement C")
        modified = bench.read_json(source / "validation.json")
        modified["artifacts"]["kernel.c"] = bench.digest(source / "kernel.c")
        bench.write_json(source / "validation.json", modified)
        raise OSError("simulated failed upload after artifact replacement")

    try:
        with (
            patch.object(FakeClient, "request", failed_upload),
            raises(ValueError) as caught,
        ):
            bench.benchmark(args)
        assert "artifacts changed during FPGA run" in str(caught.exception)
        failed_sample = args.output / "serial/01-baseline"
        assert (failed_sample / "request.json").is_file()
        assert "post_error" in (failed_sample / "history.jsonl").read_text()
        assert not (failed_sample / "summary.json").exists()
        assert not (args.output / "results.json").exists()
    finally:
        (source / "validation.json").write_bytes(original_validation)
        (source / "kernel.c").write_bytes(original_c)
        args.output = original_output

print("FPGA benchmark mock tests passed")
