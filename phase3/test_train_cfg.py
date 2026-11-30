import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from phase3 import train_cfg
from phase3.generate_cfg import load_model as load_sampling_model, sample_guided
from protgen.data.first_token import FirstTokenDataset, condition_prefix


class TinyDataset:
    vocab_size = 23

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return index


class TrainCfgTests(unittest.TestCase):
    def test_first_token_model_rejects_incompatible_datasets(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "FirstTokenDataset"):
                train_cfg.train_model("first_token_lstm", splits=(TinyDataset(), TinyDataset()),
                                      out_dir=directory, device="cpu", epochs=1,
                                      log=lambda message: None)

    def test_first_token_dataset_and_dropout_preserve_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            path.write_text("sequence,family\nAC,AcyP\nDE,HPr\n", encoding="utf-8")
            data = FirstTokenDataset(path)
            self.assertEqual(data.vocab_size, 27)
            x = torch.stack([data[0][0], data[1][0]])
            labels = torch.tensor([0, 1])
            original = x.clone()
            conditioned = condition_prefix(x, labels, data.family_token_ids, data.null_token_id)
            dropped = condition_prefix(x, labels, data.family_token_ids, data.null_token_id, 1.0)
            self.assertEqual(conditioned[:, 0].tolist(), data.family_token_ids[:2])
            self.assertEqual(dropped[:, 0].tolist(), [data.null_token_id] * 2)
            self.assertTrue(torch.equal(x, original))
            self.assertTrue(torch.equal(conditioned[:, 1:], original[:, 1:]))
            self.assertEqual(data[0][1][:3].tolist(), [3, 4, 2])

    def test_first_token_model_training_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            path.write_text("sequence,family\nAC,AcyP\nDE,HPr\n", encoding="utf-8")
            data = FirstTokenDataset(path)
            result = train_cfg.train_model(
                "first_token_lstm", splits=(data, data), run_name="first",
                out_dir=directory, device="cpu", epochs=1, batch_size=2,
                hidden_dim=4, num_layers=1, label_dropout=0.15, log=lambda message: None,
            )
            model, checkpoint = load_sampling_model("first", out_dir=directory, device="cpu")
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(checkpoint["vocab_size"], 27)
            self.assertEqual(checkpoint["first_token"]["family_token_ids"], data.family_token_ids)
            self.assertIsInstance(model.rnn, nn.LSTM)
            samples = sample_guided(model, 2, family_id=0, guidance_scale=2.0, max_len=5,
                                    first_token=checkpoint["first_token"])
            self.assertEqual(len(samples), 2)
            self.assertTrue(all(set(sample) <= set("ACDEFGHIKLMNPQRSTVWY") for sample in samples))
            with self.assertRaises(FileExistsError):
                train_cfg.train_model("first_token_lstm", splits=(data, data), run_name="first",
                                      out_dir=directory, device="cpu", epochs=1,
                                      hidden_dim=4, num_layers=1, log=lambda message: None)

    def test_zero_epochs_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "epochs"):
                train_cfg.train_model("conditional_gru", splits=(TinyDataset(), TinyDataset()),
                                      run_name="test", out_dir=directory, device="cpu",
                                      epochs=0, log=lambda message: None)
            self.assertFalse((Path(directory) / "test" / "best.pt").exists())

    def test_nonfinite_validation_never_saves_a_checkpoint(self):
        for val_nll in (float("nan"), float("inf")):
            with self.subTest(val_nll=val_nll), tempfile.TemporaryDirectory() as directory:
                model = nn.Linear(1, 1, bias=False)

                def fake_epoch(model, loader, device, optimizer=None):
                    return 1.0 if optimizer is not None else val_nll

                with patch.object(train_cfg, "build_model", return_value=model), \
                        patch.object(train_cfg, "run_epoch", side_effect=fake_epoch):
                    with self.assertRaisesRegex(RuntimeError, "validation"):
                        train_cfg.train_model("conditional_gru", splits=(TinyDataset(), TinyDataset()),
                                              run_name="test", out_dir=directory, device="cpu",
                                              epochs=1, log=lambda message: None)
                self.assertFalse((Path(directory) / "test" / "best.pt").exists())

    def test_checkpoint_retains_best_epoch_weights(self):
        model = nn.Linear(1, 1, bias=False)
        epoch = 0

        def fake_epoch(model, loader, device, optimizer=None):
            nonlocal epoch
            if optimizer is not None:
                epoch += 1
                with torch.no_grad():
                    model.weight.fill_(epoch)
                return 1.0
            return [0.1, 0.2][epoch - 1]

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(train_cfg, "build_model", return_value=model), \
                    patch.object(train_cfg, "run_epoch", side_effect=fake_epoch):
                train_cfg.train_model("conditional_gru", splits=(TinyDataset(), TinyDataset()),
                                      run_name="test", out_dir=directory, device="cpu",
                                      epochs=2, log=lambda message: None)
            checkpoint = torch.load(Path(directory) / "test" / "best.pt", map_location="cpu")
            self.assertEqual(checkpoint["epoch"], 1)
            self.assertEqual(checkpoint["state_dict"]["weight"].item(), 1.0)


if __name__ == "__main__":
    unittest.main()
