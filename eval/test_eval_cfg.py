import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

from eval.eval_cfg import compare_families
from eval.score_cfg_judge import UnguidedCfg, join_evaluation, main as score_cfg_main, summarize
from protgen.judge_metrics import judge_probabilities
from protgen.models import FamilyHead, build_model


class Finder:
    def __init__(self, scores):
        self.scores = scores

    def nearest(self, sequence):
        return None, self.scores[sequence]


class FamilyProxyTests(unittest.TestCase):
    def test_judge_requires_callable_backbone_features(self):
        with self.assertRaisesRegex(TypeError, "backbone must provide callable features"):
            judge_probabilities(FamilyHead(4), torch.nn.Identity(), ["AAA"], device="cpu")

    def test_judge_requires_tensor_features(self):
        class InvalidBackbone(torch.nn.Module):
            def features(self, x):
                return (x,)

        with self.assertRaisesRegex(TypeError, "backbone features must return a tensor"):
            judge_probabilities(FamilyHead(4), InvalidBackbone(), ["AAA"], device="cpu")

    def test_unguided_nll_feeds_null_prefix_and_keeps_residues(self):
        class RecordingModel(torch.nn.Module):
            def forward(self, x):
                self.inputs.append(x.clone())
                return torch.zeros(len(x), x.shape[1], 27)

        model = RecordingModel()
        model.inputs = []
        wrapped = UnguidedCfg(model, {"family_token_ids": [23, 24, 25], "null_token_id": 26})
        batch = torch.tensor([[1, 3, 4, 2], [1, 5, 6, 2]])
        wrapped(batch)
        self.assertEqual(model.inputs[0][:, 0].tolist(), [26, 26])
        self.assertTrue(torch.equal(model.inputs[0][:, 1:], batch[:, 1:]))

    def test_closest_ties_and_unscorable_are_distinct(self):
        finders = {
            "AcyP": Finder({"AAA": 0.9, "CCC": 0.7, "D": float("nan")}),
            "HPr": Finder({"AAA": 0.6, "CCC": 0.7, "D": float("nan")}),
            "HU": Finder({"AAA": 0.4, "CCC": 0.5, "D": float("nan")}),
        }
        scores = compare_families(["AAA", "CCC", "D", "X"], finders)
        self.assertEqual(scores["closest"].tolist(), ["AcyP", "tie", "unscorable", "unscorable"])

    def test_judge_summary_keeps_guidance_separate_and_checks_joins(self):
        samples = pd.DataFrame([
            dict(id="a", sequence="AAA", target_family="AcyP", guidance=0.0, seed=0),
            dict(id="b", sequence="CCC", target_family="AcyP", guidance=1.0, seed=0),
        ])
        evaluated = pd.DataFrame([
            dict(id="a", sequence="AAA", mean_plddt=70.0, nearest_identity=0.4, is_unique=True),
            dict(id="b", sequence="CCC", mean_plddt=80.0, nearest_identity=0.5, is_unique=True),
        ])
        joined = join_evaluation(samples, evaluated)
        joined["p_target_judge"] = [0.2, 0.9]
        joined["judge_correct"] = [False, True]
        joined["length"] = [3, 3]
        cells, summary = summarize(joined)
        self.assertEqual(cells["w"].tolist(), [-1.0, 0.0])
        self.assertEqual(summary["mean_p_judge_mean"].tolist(), [0.2, 0.9])
        evaluated.loc[0, "sequence"] = "DDD"
        with self.assertRaisesRegex(ValueError, "do not match"):
            join_evaluation(samples, evaluated)
        evaluated.loc[0, "sequence"] = "AAA"
        evaluated.loc[0, "mean_plddt"] = float("nan")
        with self.assertRaisesRegex(ValueError, "pLDDT"):
            join_evaluation(samples, evaluated)

    def test_judge_cli_loads_head_and_scores_folded_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            (runs / "lstm").mkdir(parents=True)
            (runs / "judge").mkdir()
            kwargs = dict(hidden_dim=4, num_layers=1)
            backbone = build_model("lstm", 23, **kwargs)
            head = FamilyHead(4, kind="mlp")
            torch.save(dict(model="lstm", vocab_size=23, kwargs=kwargs,
                            state_dict=backbone.state_dict()), runs / "lstm" / "best.pt")
            torch.save(dict(kind="family_head", kwargs=dict(hidden_size=4, kind="mlp"),
                            state_dict=head.state_dict(), backbone_run="lstm"),
                       runs / "judge" / "head.pt")
            samples = pd.DataFrame([
                dict(id="a", sequence="AAA", target_family="AcyP", guidance=0.0, seed=0),
                dict(id="b", sequence="CCC", target_family="AcyP", guidance=1.0, seed=0),
            ])
            evaluated = pd.DataFrame([
                dict(id="a", sequence="AAA", mean_plddt=70.0, nearest_identity=0.4, is_unique=True),
                dict(id="b", sequence="CCC", mean_plddt=80.0, nearest_identity=0.5, is_unique=True),
            ])
            samples.to_csv(root / "samples.csv", index=False)
            evaluated.to_csv(root / "eval.csv", index=False)
            args = ["score_cfg_judge.py", "--samples", str(root / "samples.csv"),
                    "--eval", str(root / "eval.csv"), "--runs", str(runs), "--judge", "judge",
                    "--out", str(root / "output"), "--device", "cpu"]
            with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
                score_cfg_main()
            summary = pd.read_csv(root / "output" / "judge_summary.csv")
            self.assertEqual(summary["w"].tolist(), [-1.0, 0.0])
            self.assertEqual(summary["mean_plddt_mean"].tolist(), [70.0, 80.0])
            self.assertTrue(summary["mean_p_judge_mean"].between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
