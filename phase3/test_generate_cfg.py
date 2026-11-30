import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

from phase3 import generate_cfg


def fake_samples(model, num_samples, **kwargs):
    return ["A" * value for value in torch.randint(1, 100, (num_samples,)).tolist()]


class GenerateCfgTests(unittest.TestCase):
    def run_cli(self, args):
        with patch.object(sys, "argv", ["generate_cfg.py", *args]), \
                patch.object(generate_cfg, "load_model", return_value=(object(), {})), \
                patch.object(generate_cfg, "sample_guided", side_effect=fake_samples), \
                contextlib.redirect_stdout(io.StringIO()):
            generate_cfg.main()

    def test_sweep_metadata_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.csv"
            second = Path(directory) / "second.csv"
            options = ["--run", "test", "--family", "0", "--scales", "0", "1",
                       "--seeds", "4", "5", "--num", "3"]
            self.run_cli([*options, "--out", str(first)])
            self.run_cli([*options, "--out", str(second)])
            frame = pd.read_csv(first)
            pd.testing.assert_frame_equal(frame, pd.read_csv(second))
            self.assertEqual(len(frame), 12)
            self.assertTrue(frame["id"].is_unique)
            self.assertEqual(frame["setting"].nunique(), 4)
            self.assertEqual(set(frame["target_family"]), {"AcyP"})
            self.assertTrue((frame.groupby(["guidance", "seed"]).size() == 3).all())
            self.assertEqual(frame.groupby("setting")["guidance"].nunique().max(), 1)
            self.assertEqual(frame.groupby("setting")["seed"].nunique().max(), 1)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.run_cli([*options, "--out", str(first)])

    def test_duplicate_sweep_settings_are_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for options in (["--scales", "0", "0"], ["--seeds", "2", "2"]):
                with self.subTest(options=options), self.assertRaises(SystemExit):
                    self.run_cli(["--run", "test", "--family", "0", *options])

    def test_single_setting_keeps_sequence_only_format(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "single.csv"
            self.run_cli(["--run", "test", "--family", "0", "--num", "3", "--out", str(output)])
            self.assertEqual(pd.read_csv(output).columns.tolist(), ["sequence"])


if __name__ == "__main__":
    unittest.main()
