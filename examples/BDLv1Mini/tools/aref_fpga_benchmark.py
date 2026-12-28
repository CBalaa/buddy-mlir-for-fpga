#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Run validated ARef images through the FPGA website in A B A B order."""

import argparse
import base64
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

VARIANTS = ("baseline", "candidate")
CASES = ("serial", "relu", "multi", "reuse")
TERMINAL = ("completed", "failed", "cancelled")
UART_PASS = re.compile(
    rb"(?m)^BDL PASS matched=(\d+) guards=pass cycles=0x([0-9a-fA-F]+)\r?\n"
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def history(path, **value):
    with (path / "history.jsonl").open("a") as stream:
        stream.write(
            json.dumps(
                {"time": datetime.now(UTC).isoformat(), **value},
                ensure_ascii=False,
            )
            + "\n"
        )


def preflight(roots, case, hardware):
    """Check validated workloads and every recorded artifact before upload."""
    common = None
    images = {}
    artifact_identity = {}
    for variant, root in roots.items():
        path = root / case
        val = read_json(path / "validation.json")
        plan = val["plan"]
        matched = plan["m"] * plan["n"]
        if (
            type(val["matched"]) is not int
            or val["matched"] != matched
            or val["aref_replay"]["matched"] != matched
            or val["plan_matches_emitted_program"] is not True
            or not val["simulations_by_queue_limit"]
        ):
            raise ValueError(f"{path}: incomplete program validation")
        for name, expected in val["artifacts"].items():
            if Path(name).name != name or digest(path / name) != expected:
                raise ValueError(f"{path}: stale artifact {name}")
        for name in ("kernel.input.mlir", "kernel.c", "kernel.bin"):
            if name not in val["artifacts"]:
                raise ValueError(f"{path}: missing artifact {name}")
        device = val["device"]
        if device["uart_clock_hz"] != hardware["clockHz"]:
            raise ValueError(f"{path}: UART clock differs from hardware")
        for check in (val["generated_c"], device["bin_replay"]):
            if check["matched"] != matched or check["guards"] is not True:
                raise ValueError(f"{path}: incomplete C or BIN validation")
        for stage in ("input", "tile", "contract"):
            check = val["host"][stage]
            if (
                check["matched"] != matched
                or check["guards"] is not True
                or check["inputs_unchanged"] is not True
            ):
                raise ValueError(f"{path}: incomplete host validation")
        options = val["options"]
        info = {
            "kernel": {
                key: plan[key]
                for key in ("m", "n", "k", "nk", "init", "inplace", "relu")
            },
            "input_sha256": val["artifacts"]["kernel.input.mlir"],
            "seed": val["seed"],
            "reference": val["reference"],
            "result_sha256": val["result_sha256"],
            "reference_sha256": val["toolchain"]["reference_sha256"],
            "matched": matched,
            "configuration": {
                key: options[key]
                for key in (
                    "tile_m",
                    "tile_n",
                    "tile_k",
                    "panel_k",
                    "mode",
                    "aref",
                )
            },
            "device": {
                key: device[key]
                for key in (
                    "uart_clock_hz",
                    "spm_base",
                    "march",
                    "host_page_sha256",
                )
            },
        }
        if common is None:
            common = info
        elif common != info:
            raise ValueError(
                f"{path}: workload or compilation configuration differs"
            )
        images[variant] = val["artifacts"]["kernel.bin"]
        artifact_identity[variant] = {
            "validation_sha256": digest(path / "validation.json"),
            "artifacts": val["artifacts"],
        }
        size = (path / "kernel.bin").stat().st_size
        if not 0 < size <= 4 * 1024 * 1024:
            raise ValueError(f"{path}: browser upload requires BIN up to 4 MiB")
    return {
        "workload": common,
        "kernel_sha256": images,
        "artifact_identity": artifact_identity,
    }


class Client:
    def __init__(self, endpoint, timeout):
        self.endpoint = endpoint.rstrip("/")
        if not self.endpoint.endswith("/api/performance/v1/jobs"):
            self.endpoint += "/api/performance/v1/jobs"
        if urllib.parse.urlsplit(self.endpoint).scheme not in ("http", "https"):
            raise ValueError("endpoint must use HTTP or HTTPS")
        self.timeout = timeout
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({})
        )

    def request(self, suffix, data=None):
        payload = None if data is None else json.dumps(data).encode()
        req = urllib.request.Request(
            self.endpoint + suffix,
            data=payload,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
        )
        with self.opener.open(req, timeout=self.timeout) as response:
            return response.read()

    def jobs(self, query):
        return json.loads(
            self.request("?" + urllib.parse.urlencode({"archiveQuery": query}))
        )

    def find(self, query, field):
        reply = self.jobs(query)
        rows = {
            row["id"]: row
            for group in ("active", "archive")
            for row in reply.get(group, [])
            if row.get(field) == query
        }
        if len(rows) > 1:
            raise ValueError(f"ambiguous FPGA job {query}")
        return next(iter(rows.values()), None)


def validate_request(request, args, image_sha256, matched):
    for key, value in {
        "submitter": args.submitter,
        "board": args.board,
        "mode": "uhd",
        "depth": 32768,
        "serialSeconds": 60,
        "exportWaveform": False,
        "exportSerial": True,
        "bin_sha256": image_sha256,
        "expected_matched": matched,
    }.items():
        if request.get(key) != value:
            raise ValueError(f"saved request differs for {key}")
    if "bin" in request or "patch" in request or request.get("liveSerial"):
        raise ValueError("saved request has unsupported routing or payload")
    if not isinstance(request.get("name"), str) or not request["name"]:
        raise ValueError("saved request has no unique name")


def validate_sample(path, request, hardware):
    job = read_json(path / "job.json")
    submission = read_json(path / "submission.json")
    if (
        job["id"] != submission["id"]
        or job["name"] != request["name"]
        or job["status"] != "completed"
        or job["board"] != request["board"]
        or job["hardware"] != hardware
        or job["submitter"] != request["submitter"]
        or job.get("error")
        or type(job.get("seq")) is not int
        or job["seq"] <= 0
        or job.get("mode") != request["mode"]
        or job.get("requestedMode") != request["mode"]
        or job.get("serialSeconds") != request["serialSeconds"]
        or job.get("serialExported") is not True
        or job.get("waveformExported") is not False
        or job.get("depth") != request["depth"]
        or job.get("requestedBoard") != request["board"]
        or job.get("liveSerial") is not False
    ):
        raise ValueError(
            f"{path}: FPGA job status, identity or hardware differs"
        )
    if digest(path / "archived.bin") != request["bin_sha256"]:
        raise ValueError(f"{path}: archived BIN differs from uploaded image")
    uart = (path / "uart.txt").read_bytes()
    lines = uart.splitlines()
    passes = UART_PASS.findall(uart)
    if (
        lines.count(b"BDL BOOT") != 1
        or len(passes) != 1
        or len(re.findall(rb"(?m)^BDL PASS\b", uart)) != 1
        or re.search(rb"(?i)\b(?:FAIL|TRAP|mismatch)\b", uart)
        or uart.find(b"BDL BOOT") >= uart.find(b"BDL PASS")
        or int(passes[0][0]) != request["expected_matched"]
        or int(passes[0][1], 16) <= 0
    ):
        raise ValueError(
            f"{path}: incomplete or unsuccessful UART correctness report"
        )
    return {
        "board_run": True,
        "job_id": job["id"],
        "job_seq": job.get("seq"),
        "service_status": job["status"],
        "board": job["board"],
        "hardware": job["hardware"],
        "bin_sha256": request["bin_sha256"],
        "archived_bin_matched": True,
        "matched": int(passes[0][0]),
        "cycles": int(passes[0][1], 16),
        "verdict": "PASS",
        "warnings": [
            line.decode(errors="replace")
            for line in lines
            if line.startswith(b"[UART")
        ]
        + ([job["notice"]] if job.get("notice") else []),
    }


def sample(client, args, path, image, request, hardware):
    path.mkdir(parents=True, exist_ok=True)
    saved = path / "request.json"
    expected_matched = request["expected_matched"]
    if saved.exists():
        request = read_json(saved)
    validate_request(request, args, digest(image), expected_matched)
    submission = path / "submission.json"
    if not submission.exists():
        if saved.exists():
            job = client.find(request["name"], "name")
            if job is None:
                raise ValueError(
                    f"{path}: previous POST may have succeeded. No matching job found. "
                    "Resolve the prior submission before creating another request."
                )
        else:
            queue = client.jobs("")
            board = next(
                (
                    row
                    for row in queue.get("workerBoards", [])
                    if row["id"] == args.board
                ),
                None,
            )
            if (
                board is None
                or not board.get("online")
                or board.get("held")
                or board.get("hardware") != hardware
            ):
                raise ValueError(
                    "requested board is unavailable or hardware differs"
                )
            write_json(saved, request)
            history(path, event="post_started", name=request["name"])
            payload = {
                key: value
                for key, value in request.items()
                if key not in ("bin_sha256", "expected_matched")
            }
            image_bytes = image.read_bytes()
            if hashlib.sha256(image_bytes).hexdigest() != request["bin_sha256"]:
                raise ValueError("BIN changed before upload")
            payload["bin"] = base64.b64encode(image_bytes).decode()
            try:
                job = json.loads(client.request("/browser", payload))
            except (OSError, ValueError) as exc:
                history(path, event="post_error", error=str(exc))
                job = client.find(request["name"], "name")
                if job is None:
                    raise ValueError(
                        f"{path}: POST outcome is uncertain. Resume to search by name."
                    ) from exc
        if not isinstance(job.get("id"), str) or not re.fullmatch(
            r"[a-f0-9]{24}", job["id"]
        ):
            raise ValueError("upload response has no valid job ID")
        write_json(submission, job)
    job_id = read_json(submission)["id"]
    if (path / "summary.json").exists():
        result = validate_sample(path, request, hardware)
        if result != read_json(path / "summary.json"):
            raise ValueError(f"{path}: saved summary differs from raw evidence")
        return result
    deadline = time.monotonic() + args.job_timeout
    errors = 0
    while True:
        try:
            job = client.find(job_id, "id")
            if job is None:
                raise ValueError(f"job {job_id} not found in queue/archive")
            write_json(path / "job.json", job)
            history(path, event="poll", job=job)
            errors = 0
        except (OSError, ValueError) as exc:
            history(path, event="poll_error", error=str(exc))
            errors += 1
            if errors >= 3:
                raise
            job = None
        if job is not None and job["status"] in TERMINAL:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{path}: job {job_id} remains unfinished")
        time.sleep(args.poll_seconds)
    for flag, suffix, name in (
        ("hasUart", "/uart", "uart.txt"),
        ("hasBin", "/bin", "archived.bin"),
    ):
        if job.get(flag):
            try:
                (path / name).write_bytes(client.request(f"/{job_id}{suffix}"))
            except OSError as exc:
                history(
                    path, event="download_error", artifact=name, error=str(exc)
                )
                raise
    result = validate_sample(path, request, hardware)
    write_json(path / "summary.json", result)
    return result


def summarize(cycles, images):
    a, b = (cycles[key] for key in VARIANTS)
    spread = {key: max(seq) - min(seq) for key, seq in cycles.items()}
    changed = images["baseline"] != images["candidate"]
    return {
        "cycles": cycles,
        "spread_cycles": spread,
        "mean_cycles": {key: mean(seq) for key, seq in cycles.items()},
        "paired_delta_cycles": [y - x for x, y in zip(a, b)],
        "mean_delta_percent": (mean(b) - mean(a)) * 100 / mean(a),
        "image_changed": changed,
        "stable_improvement": changed
        and max(b) < min(a)
        and mean(a) - mean(b) > max(spread.values()),
    }


def benchmark(args):
    roots = {key: getattr(args, key + "_root") for key in VARIANTS}
    hardware = {
        "release": args.release,
        "commit": args.hardware_commit,
        "clockHz": args.clock_hz,
    }
    cases = {case: preflight(roots, case, hardware) for case in args.cases}
    client = Client(args.endpoint, args.http_timeout)
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = args.output / "inputs.json"
    report = {
        "board_run": True,
        "board": args.board,
        "hardware": hardware,
        "endpoint": client.endpoint,
        "submitter": args.submitter,
        "cases": cases,
    }
    if inputs.exists():
        previous = read_json(inputs)
        if {
            key: value for key, value in previous.items() if key != "run_id"
        } != report:
            raise ValueError(
                "benchmark inputs changed since the first invocation"
            )
        run_id = previous["run_id"]
    else:
        run_id = (
            datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
            + "-"
            + uuid.uuid4().hex[:6]
        )
        write_json(inputs, {**report, "run_id": run_id})
    for name, case in cases.items():
        cycles = {key: [] for key in VARIANTS}
        seen_jobs = set()
        last_seq = 0
        for index, variant in enumerate(VARIANTS * 2, 1):
            if preflight(roots, name, hardware) != case:
                raise ValueError(
                    "benchmark artifacts changed between FPGA runs"
                )
            path = args.output / name / f"{index:02d}-{variant}"
            image = roots[variant] / name / "kernel.bin"
            request = {
                "name": f"aref-{run_id}-{name}-{index:02d}-{variant}",
                "description": f"ARef {name} {variant} sample {index}, bit-identical GEMM verification",
                "submitter": args.submitter,
                "board": args.board,
                "mode": "uhd",
                "depth": 32768,
                "serialSeconds": 60,
                "exportWaveform": False,
                "exportSerial": True,
                "bin_sha256": case["kernel_sha256"][variant],
                "expected_matched": case["workload"]["matched"],
            }
            try:
                result = sample(client, args, path, image, request, hardware)
            finally:
                if preflight(roots, name, hardware) != case:
                    raise ValueError(
                        "benchmark artifacts changed during FPGA run"
                    )
            if result["job_id"] in seen_jobs or result["job_seq"] <= last_seq:
                raise ValueError(
                    "FPGA samples must use distinct jobs in strictly increasing sequence order"
                )
            seen_jobs.add(result["job_id"])
            last_seq = result["job_seq"]
            cycles[variant].append(result["cycles"])
            print(
                f"{name} {index:02d} {variant} PASS cycles={result['cycles']}",
                flush=True,
            )
        case.update(summarize(cycles, case["kernel_sha256"]))
        write_json(args.output / "results.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for variant in VARIANTS:
        parser.add_argument("--" + variant + "-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--submitter", required=True)
    parser.add_argument("--board", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--hardware-commit", required=True)
    parser.add_argument("--clock-hz", type=int, required=True)
    parser.add_argument("--cases", nargs="+", default=list(CASES))
    parser.add_argument("--http-timeout", type=float, default=60)
    parser.add_argument("--poll-seconds", type=float, default=3)
    parser.add_argument("--job-timeout", type=float, default=1800)
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z]{2,40}", args.submitter):
        parser.error("submitter must be the user's full name in pinyin")
    if (
        args.clock_hz <= 0
        or min(args.http_timeout, args.poll_seconds, args.job_timeout) <= 0
    ):
        parser.error("clock and timeout values must be positive")
    if len(set(args.cases)) != len(args.cases) or any(
        Path(name).name != name or name in ("", ".", "..")
        for name in args.cases
    ):
        parser.error("expected distinct case directory names")
    try:
        benchmark(args)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(1, f"FPGA benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
