from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import human_bytes, load_config  # noqa: E402
from fetch_artifacts import checkpoint_prefix, requested_patterns  # noqa: E402


class HarnessTests(unittest.TestCase):
    def test_pins_are_full_hashes(self) -> None:
        cfg = load_config()
        self.assertRegex(cfg["upstream"]["commit"], r"^[0-9a-f]{40}$")
        self.assertRegex(cfg["huggingface"]["revision"], r"^[0-9a-f]{40}$")

    def test_dataset_manifest_has_sizes_and_hashes(self) -> None:
        cfg = load_config()
        self.assertEqual(set(cfg["datasets"]), {"pusht", "cube", "reacher", "tworoom"})
        for value in cfg["datasets"].values():
            self.assertGreater(value["bytes"], 0)
            self.assertRegex(value["sha256"], r"^[0-9a-f]{64}$")

    def test_pattern_selection(self) -> None:
        args = argparse.Namespace(
            checkpoint=True,
            model="intact",
            training="four_task",
            seed=3072,
            task="reacher",
            datasets=["reacher"],
        )
        patterns, expected = requested_patterns(args, load_config())
        self.assertIn("checkpoints/intact/four_task/seed3072/reacher/*", patterns)
        self.assertIn("datasets/reacher.h5", patterns)
        self.assertEqual(len(expected), 2)

    def test_checkpoint_prefix(self) -> None:
        self.assertEqual(
            checkpoint_prefix("intact", "single_task", 3074, "cube"),
            "checkpoints/intact/single_task/seed3074/cube",
        )

    def test_human_bytes(self) -> None:
        self.assertEqual(human_bytes(1024), "1.00 KiB")

    def test_default_reported_result_is_pinned(self) -> None:
        path = ROOT / "config" / "reported_results.json"
        values = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(values["checkpoints"]["intact/four_task/seed3072/reacher/direct"], 93.0)



if __name__ == "__main__":
    unittest.main()

