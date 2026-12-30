# RUN: %PYTHON %s
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.
"""Check CLI schedule selection and timing dispatch without running a model."""

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples/BDLv1Mini/tools")
)
import bdl


class PolicyTests(TestCase):
    def test_selected_off_is_explicit(self):
        # An absent sw-pipeline option lets the target choose its own
        # schedule. The selected candidate must retain its explicit "off".
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = bdl.Pipeline(tmp, tmp, tmp)
            with (
                patch.object(pipeline, "run", return_value={}) as run,
                patch.object(
                    bdl.physical_machine,
                    "simulate",
                    side_effect=[
                        {"metrics": {"cycles": n}} for n in (1, 4, 3, 2)
                    ],
                ),
            ):
                pipeline.lower({}, scheduled=True, sw_pipeline="auto")
                modes = [
                    call.args[2]
                    for call in run.call_args_list
                    if call.args[0] == "kernel.aref.mlir"
                ]
                self.assertEqual(modes[0], "--bdl-map=sw-pipeline=off")
                self.assertEqual(modes[-1], modes[0])
                report = Path(tmp) / "sw_pipeline_candidates.json"
                self.assertEqual(
                    json.loads(report.read_text())["selected"], "off"
                )
                run.reset_mock()
                pipeline.lower({}, scheduled=True)
                self.assertEqual(run.call_args_list[0].args[2], "--bdl-map")

    def compile(self, panel, *options):
        # Keep the real CLI and compile_kernel. Only the plan knows whether
        # the target selected panel overlap after parsing the arguments.
        ideal = {
            "pipeline": "both",
            "order": "nm",
            "tile_m": 32,
            "tile_n": 32,
            "depth": 2,
            "window": 4,
            "reuse": True,
            "metrics": {},
        }
        with tempfile.TemporaryDirectory() as tmp:
            argv = [
                "bdl.py",
                "--shape",
                "512",
                "512",
                "512",
                "--layout",
                "nk",
                "--initial",
                "separate",
                "-o",
                tmp,
                *options,
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(bdl, "toolchain", return_value={}),
                patch.object(bdl.Pipeline, "optimize"),
                patch.object(bdl.Pipeline, "schedule", return_value=ideal),
                patch.object(
                    bdl.Pipeline,
                    "lower",
                    return_value={"panel_pipeline": panel},
                ),
                patch.object(
                    bdl.Pipeline, "validate", return_value={"device": None}
                ),
                patch.object(
                    bdl.Pipeline, "timing", return_value={"version": 1}
                ),
                patch.object(
                    bdl.Pipeline, "timing_v2", return_value={"version": 2}
                ),
            ):
                return bdl.compile_kernel(bdl.parse_args())

    def test_auto_overlap_timing(self):
        result = self.compile("overlap", "--timing")
        self.assertNotIn("mapping", result)
        self.assertEqual(result["physical_v2"], {"version": 2})
        self.assertIn("ideal_schedule.json", result["artifacts"])
        result = self.compile("off", "--timing")
        self.assertEqual(result["mapping"], {"version": 1})
        self.assertNotIn("physical_v2", result)

    def test_auto_overlap_rejects_v1_machine(self):
        with self.assertRaisesRegex(ValueError, "--physical-machine-v2"):
            self.compile("overlap", "--physical-machine", "v1.json")


if __name__ == "__main__":
    main()
