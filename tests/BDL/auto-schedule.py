# RUN: %PYTHON %s %S/Inputs
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Exercise the production automatic selector through a low-level driver.

No high-level ARef pass, numerical kernel or device model is executed.
"""

import argparse
import hashlib
import json
import os
import re
import runpy
import subprocess
import tempfile
from pathlib import Path


def check(inputs, opt, driver, helpers):
    proof = runpy.run_path(str(helpers / "k-residency.py"))
    cases, rejected = [], []

    def run(arguments, **kwargs):
        return subprocess.run(
            [str(item) for item in arguments],
            text=True,
            capture_output=True,
            check=True,
            **kwargs,
        )

    def verify(source):
        result = run(
            [opt, "--bdl-verify", "--bdl-print-plan", "-o", os.devnull],
            input=source,
        )
        return json.loads(result.stderr)

    def emit(source):
        return run(
            [opt.with_name("buddy-translate"), "--bdl-to-c"], input=source
        ).stdout

    def schedule(fixture, **options):
        return run(
            [
                driver,
                fixture,
                *[
                    f"--{key.replace('_', '-')}={str(value).lower()}"
                    for key, value in options.items()
                ],
            ]
        ).stdout

    def candidate(name, fixture, *, retained, **options):
        source = schedule(fixture, automatic=True, **options)
        plan = verify(source)
        c = emit(source)
        assert plan.get("retain_b", False) == retained, name
        assert plan.get("k_order", "forward") == (
            "alternating" if retained else "forward"
        ), name
        item = {
            "name": name,
            "retained": retained,
            "shape": [plan[axis] for axis in "mnk"],
        }
        if retained:
            item["operands"] = proof["prove_physical_operands"](plan)
            item["addresses"] = proof["prove_c"](plan, c)
        cases.append(item)
        return plan, c

    with tempfile.TemporaryDirectory() as temporary:
        temporary = Path(temporary)
        fixtures = {}
        for k in (128, 256):
            name = "k-residency-min-k.mlir" if k == 128 else "k-residency.mlir"
            source = (inputs / name).read_text()
            # Start from an explicit forward stream. Only the real selector
            # may choose alternating K and B retention for the new schedule.
            source, order = re.subn(
                r'k_order = "alternating", ', "", source, count=1
            )
            source, retention = re.subn(
                r"retain_b = true, ", "", source, count=1
            )
            source = re.sub(
                r"(bdl\.rvm\.load <[^\n>]*)\, first = true", r"\1", source
            )
            assert order == retention == 1
            fixtures[k] = temporary / name
            fixtures[k].write_text(source)
            verify(source)

            # Legal fixture points allow both K extents. Actual defaults
            # keep K128 forward because its later transfer points need more
            # independent work than the retained schedule can provide.
            policies = (
                ("fixture", {"auto_resident": False}, True),
                (
                    "default-explicit-resident",
                    {"default_points": True, "auto_resident": False},
                    k == 256,
                ),
                (
                    "default-auto-resident",
                    {"default_points": True, "auto_resident": True},
                    k == 256,
                ),
            )
            for label, options, retained in policies:
                for inner in (2, 3, 4, 5):
                    for outer in (1, 2, 3, 4):
                        candidate(
                            f"{label}-k{k}-m{inner}-n{outer}",
                            fixtures[k],
                            m=inner * 32,
                            n=outer * 64,
                            retained=retained,
                            **options,
                        )
            candidate(
                f"single-M-k{k}",
                fixtures[k],
                m=32,
                n=256,
                auto_resident=False,
                retained=False,
            )

        candidate(
            "short-K64",
            fixtures[256],
            m=256,
            n=256,
            k=64,
            tk=64,
            default_points=True,
            auto_resident=False,
            retained=False,
        )
        hashes = {
            512: "1c27cbad1498349652bd83d9802358dd78126e24315c73a5a82c313194a23618",
            1024: "ad8b38e699da431e5a224ddc008d928555c9c1b65a457176554ed6e72812d96c",
        }
        for size, expected in hashes.items():
            plan, c = candidate(
                f"accepted-panel-{size}",
                inputs / "prologue-panel.mlir",
                m=size,
                n=size,
                k=size,
                retained=False,
            )
            assert plan["panel_pipeline"] == "overlap"
            assert hashlib.sha256(c.encode()).hexdigest() == expected

        # Explicit low-level scheduling retains its requested forward order
        # and never calls the automatic selector unless asked to do so.
        forward = (inputs / "column-handoff.mlir").read_text()
        explicit = schedule(inputs / "column-handoff.mlir")
        assert verify(explicit) == verify(forward)
        assert emit(explicit) == emit(forward)
        cases.append({"name": "explicit-forward", "retained": False})

        for name, options in (
            ("legacy", {"gemm_schedule": "legacy"}),
            ("invalid-consumer", {"event_consumer": "invalid"}),
            ("no-automatic-candidate", {"drain_at": 0}),
        ):
            result = schedule(
                fixtures[256], automatic=True, expect_rejected=True, **options
            )
            assert result == "rejected candidate preserved exactly\n", name
            rejected.append(name)

    assert len(cases) == 102 and len(rejected) == 3
    assert sum(item["retained"] for item in cases) == 64
    return {
        "cases": len(cases) + len(rejected),
        "retained_cases": 64,
        "rejected_and_unchanged": rejected,
        "preserved": ["explicit-forward", "512x512x512", "1024x1024x1024"],
        "kernel_executed": False,
        "simulator_run": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--opt", type=Path, default=os.environ.get("BUDDY_OPT"))
    parser.add_argument("--driver", type=Path)
    parser.add_argument("--helpers", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    if args.opt is None:
        parser.error("--opt or BUDDY_OPT must identify buddy-opt")
    driver = args.driver or args.opt.with_name("buddy-bdl-schedule-test")
    print(
        json.dumps(check(args.inputs, args.opt, driver, args.helpers), indent=2)
    )


if __name__ == "__main__":
    main()
