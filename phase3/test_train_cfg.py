import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from phase3 import train_cfg


class TinyDataset:
    vocab_size = 23

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return index


class TrainCfgTests(unittest.TestCase):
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
