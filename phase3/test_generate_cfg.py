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


class PrefixModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.prefixes = []

    def forward(self, x):
        self.prefixes.append(x.clone())
        logits = torch.full((len(x), x.shape[1], 27), -100.0)
        conditional = x[:, 0] == 23
        logits[:, -1, 3] = torch.where(conditional, 20.0, -20.0)
        logits[:, -1, 4] = torch.where(conditional, -20.0, 20.0)
        logits[:, -1, 23:] = 100.0
        return logits


class BranchModel(torch.nn.Module):
    # Residue A (token 3) is favoured unconditionally and C (token 4) under the conditional branch,
    # so guidance past w=0 extrapolates away from A and only the mixing formula produces C.
    def forward(self, x, y=None):
        conditional = torch.ones(len(x), dtype=torch.bool) if y is not None else x[:, 0] == 23
        logits = torch.full((len(x), x.shape[1], 27), -1000.0)
        logits[:, -1, 3] = torch.where(conditional, 100.0, 300.0)
        logits[:, -1, 4] = 0.0
        return logits


def fake_samples(model, num_samples, **kwargs):
    return ["A" * value for value in torch.randint(1, 100, (num_samples,)).tolist()]


class GenerateCfgTests(unittest.TestCase):
    def test_first_token_cfg_uses_matching_prefixes_and_masks_labels(self):
        tokens = {"family_token_ids": [23, 24, 25], "null_token_id": 26}
        for scale, expected in ((0.0, "CC"), (1.0, "AA"), (2.0, "AA")):
            with self.subTest(scale=scale):
                model = PrefixModel()
                samples = generate_cfg.sample_guided(model, 1, family_id=0,
                                                     guidance_scale=scale, max_len=3,
                                                     first_token=tokens)
                self.assertEqual(samples, [expected])
                if scale == 2.0:
                    self.assertEqual([p[0, 0].item() for p in model.prefixes], [23, 26, 23, 26])
                    self.assertTrue(torch.equal(model.prefixes[2][:, 1:], model.prefixes[3][:, 1:]))

    def test_guidance_mixes_unconditional_and_conditional_logits_on_both_paths(self):
        tokens = {"family_token_ids": [23, 24, 25], "null_token_id": 26}
        for path, extra in (("first_token", {"first_token": tokens}), ("class_embedding", {})):
            for scale, expected in ((0.0, "AA"), (1.0, "AA"), (2.0, "CC")):
                with self.subTest(path=path, scale=scale):
                    samples = generate_cfg.sample_guided(BranchModel(), 1, family_id=0,
                                                         guidance_scale=scale, max_len=3, **extra)
                    self.assertEqual(samples, [expected])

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
            self.assertTrue((frame["w"] == frame["guidance"] - 1).all())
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
