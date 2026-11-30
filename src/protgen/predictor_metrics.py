"""
how well the family predictor does, and the non-deep baseline it has to beat

    train, val = load_splits(splits=("train", "val"))
    table = composition_baseline(train, val)          # one row per prefix-length bin

    head, backbone, _ = load_head("lstm_s0_head_linear_s0")
    probe = prefix_metrics(head, backbone, val)       # absolute and relative bins, same metrics

The baseline says how much of this is aminoacid composition and how much is order. A frozen
backbone linear probe that does not beat a logistic regression on residue frequencies has not
shown that the generator's representation carries family information, but it actually shows
that the residue histogram does
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

from protgen.data import FAMILIES, ProteinDataset
from protgen.models.classifier import FamilyHead, valid_positions
from protgen.models.mlp import FIRST_RESIDUE, NUM_AA
from protgen.training import resolve_device


PREFIX_LENGTHS: tuple[int, ...] = (1, 2, 5, 10, 20, 40, 60, 80, 100) # to make sure baseline and prefix_metrics land in the same bins
FULL_BIN = "full" # appended as a separate row rather than a number, because it is a different quantity
INVERSE_PENALTY: float = 1.0 # so the torch fit below is the same estimator the baseline was first measured with
METRIC_COLUMNS: tuple[str, ...] = ("accuracy", "macro_f1", "mean_p_true", "mean_entropy_bits", "ece") # column order both this table and prefix_metrics emit
N_RELATIVE_BINS: int = 10 # i/L in (0, 0.1], (0.1, 0.2], ... (0.9, 1.0]


def prob_metrics(probs: np.ndarray, y: np.ndarray, *, num_classes: int, n_ece_bins: int = 10) -> dict[str, float]:
    if probs.ndim != 2:
        raise ValueError(f"probs must be (N, C), got {probs.shape}")
    if probs.shape[0] != y.shape[0]:
        raise ValueError(f"probs has {probs.shape[0]} rows but y has {y.shape[0]}")
    predicted = probs.argmax(axis=1)

    # macro F1 by hand over every class
    f1_scores = []
    for c in range(num_classes):
        true_positive = float(((predicted == c) & (y == c)).sum())
        predicted_positive = float((predicted == c).sum())
        actual_positive = float((y == c).sum())
        denominator = predicted_positive + actual_positive
        f1_scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)

    p_true = probs[np.arange(len(y)), y]
    entropy_bits = -(probs * np.log2(np.clip(probs, 1e-12, None))).sum(axis=1)

    confidence = probs.max(axis=1)
    correct = (predicted == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_ece_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lo) & (confidence <= hi) if lo > 0 else (confidence <= hi)
        n_in_bin = int(in_bin.sum())
        if n_in_bin:
            ece += n_in_bin / len(y) * abs(correct[in_bin].mean() - confidence[in_bin].mean())

    return dict(accuracy=float(correct.mean()), macro_f1=float(np.mean(f1_scores)),
                mean_p_true=float(p_true.mean()), mean_entropy_bits=float(entropy_bits.mean()),
                ece=float(ece))


def per_class_f1(probs: np.ndarray, y: np.ndarray, *, num_classes: int) -> list[float]:
    # per-class F1, in class-index order
    predicted = probs.argmax(axis=1)
    scores = []
    for c in range(num_classes):
        true_positive = float(((predicted == c) & (y == c)).sum())
        denominator = float((predicted == c).sum()) + float((y == c).sum())
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return scores


def per_class_recall(probs: np.ndarray, y: np.ndarray, *, num_classes: int) -> list[float]:
    # per-family accuracy
    predicted = probs.argmax(axis=1)
    out = []
    for c in range(num_classes):
        actual = float((y == c).sum())
        out.append(float("nan") if actual == 0 else float(((predicted == c) & (y == c)).sum()) / actual)
    return out


def confusion_counts(probs: np.ndarray, y: np.ndarray, *, num_classes: int) -> np.ndarray:
    # (C, C) int counts, rows = true family, columns = predicted family
    predicted = probs.argmax(axis=1)
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_c in range(num_classes):
        for pred_c in range(num_classes):
            matrix[true_c, pred_c] = int(((y == true_c) & (predicted == pred_c)).sum())
    return matrix


def _class_names(num_classes: int) -> list[str]:
    # the family names when there are three of them, otherwise plain indices (tiny synthetic tests)
    if num_classes == len(FAMILIES):
        return list(FAMILIES)
    return [str(c) for c in range(num_classes)]


def _bin_row(bin_kind: str, bin_label: str, probs: np.ndarray, y: np.ndarray, *,
             n_seq: int, num_classes: int, n_ece_bins: int = 10) -> dict[str, float | int | str]:
    names = _class_names(num_classes)
    f1 = per_class_f1(probs, y, num_classes=num_classes)
    recall = per_class_recall(probs, y, num_classes=num_classes)
    matrix = confusion_counts(probs, y, num_classes=num_classes)
    row: dict[str, float | int | str] = dict(
        bin_kind=bin_kind, bin=bin_label, n=int(len(y)), n_seq=int(n_seq),
        **prob_metrics(probs, y, num_classes=num_classes, n_ece_bins=n_ece_bins))
    for c, name in enumerate(names):
        row[f"f1_{name}"] = f1[c]
        row[f"recall_{name}"] = recall[c]
        row[f"n_{name}"] = int((y == c).sum())
    for true_c, true_name in enumerate(names):
        for pred_c, pred_name in enumerate(names):
            row[f"cm_{true_name}_{pred_name}"] = int(matrix[true_c, pred_c])
    return row


def head_probabilities(head: FamilyHead, backbone: torch.nn.Module, dataset: ProteinDataset, *,
                       device: str | torch.device | None = None, batch_size: int = 256
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # score every prefix of every sequence in ONE forward pass per batch
    device = resolve_device(device)
    head = head.to(device)
    backbone = backbone.to(device)
    was_training = head.training
    head.eval()
    backbone.eval()
    loader = DataLoader(dataset, batch_size=batch_size)
    probs_chunks, label_chunks, length_chunks = [], [], []
    try:
        with torch.inference_mode():
            for x, _target, y, length in loader:
                h = backbone.features(x.to(device))
                logits = head(h)
                probs_chunks.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
                label_chunks.append(y.cpu().numpy())
                length_chunks.append(length.cpu().numpy())
    finally:
        head.train(was_training)
    return (np.concatenate(probs_chunks, axis=0),
            np.concatenate(label_chunks, axis=0).astype(np.int64),
            np.concatenate(length_chunks, axis=0).astype(np.int64))


def prefix_metrics(head: FamilyHead, backbone: torch.nn.Module, dataset: ProteinDataset, *,
                   device: str | torch.device | None = None, batch_size: int = 256,
                   log=print) -> pd.DataFrame:
    # one row per (bin_kind, bin)
    probs, y, lengths = head_probabilities(head, backbone, dataset, device=device, batch_size=batch_size)
    num_classes = probs.shape[-1]
    names = _class_names(num_classes)
    longest = int(lengths.max())
    rows: list[dict[str, float | int | str]] = []

    for prefix_len in PREFIX_LENGTHS:
        if prefix_len > longest:
            # no sequence in this split reaches that position, so the bin is dropped
            log(f"  bin {prefix_len:>5} | no sequence is that long (max {longest}), skipping")
            continue
        keep = lengths >= prefix_len
        row = _bin_row("absolute", str(prefix_len), probs[keep, prefix_len, :], y[keep],
                       n_seq=int(keep.sum()), num_classes=num_classes)
        rows.append(row)
        log(f"  bin {row['bin']:>5} | n {row['n']:5d} | acc {row['accuracy']:.4f}"
            f" | macro-F1 {row['macro_f1']:.4f} | p_true {row['mean_p_true']:.4f}")

    at_full = probs[np.arange(len(y)), lengths, :]
    row = _bin_row("absolute", FULL_BIN, at_full, y, n_seq=len(y), num_classes=num_classes)
    rows.append(row)
    log(f"  bin {FULL_BIN:>5} | n {row['n']:5d} | acc {row['accuracy']:.4f}"
        f" | macro-F1 {row['macro_f1']:.4f} | p_true {row['mean_p_true']:.4f}")

    valid = valid_positions(torch.from_numpy(lengths), probs.shape[1]).numpy()
    position = np.arange(probs.shape[1])[None, :]
    fraction = position / np.maximum(lengths, 1)[:, None]
    bin_index = np.clip(np.ceil(fraction * N_RELATIVE_BINS).astype(np.int64) - 1, 0, N_RELATIVE_BINS - 1)
    sequence_index = np.broadcast_to(np.arange(len(y))[:, None], valid.shape)
    labels_grid = np.broadcast_to(y[:, None], valid.shape)
    for b in range(N_RELATIVE_BINS):
        selected = valid & (bin_index == b)
        lo, hi = b / N_RELATIVE_BINS, (b + 1) / N_RELATIVE_BINS
        label = f"({lo:.1f}, {hi:.1f}]"
        if not selected.any():
            log(f"  bin {label:>12} | no valid position falls in this bin, skipping")
            continue
        row = _bin_row("relative", label, probs[selected], labels_grid[selected],
                       n_seq=int(np.unique(sequence_index[selected]).size),
                       num_classes=num_classes)
        rows.append(row)
        log(f"  bin {label:>12} | n {row['n']:6d} | acc {row['accuracy']:.4f}"
            f" | macro-F1 {row['macro_f1']:.4f} | p_true {row['mean_p_true']:.4f}")

    columns = ["bin_kind", "bin", "n", "n_seq", *METRIC_COLUMNS]
    columns += [f"{stat}_{name}" for name in names for stat in ("f1", "recall", "n")]
    columns += [f"cm_{true_name}_{pred_name}" for true_name in names for pred_name in names]
    return pd.DataFrame(rows, columns=columns)


def prefix_composition(dataset: ProteinDataset, prefix_len: int | None) -> tuple[np.ndarray, np.ndarray]:
    # residue-frequency vectors of the prefix x_1:i, and the labels that go with them

    tokens: Tensor = dataset.tokens                                   # (N, max_length) int64
    lengths = torch.as_tensor(dataset.lengths, dtype=torch.long)      # (N,)
    labels: Tensor = dataset.labels                                   # (N,)

    if prefix_len is None:
        keep = lengths >= 1
        # (N, max_length) bool: the residue positions of each row, 1 .. L
        position = torch.arange(tokens.size(1))                       # (max_length,)
        in_prefix = (position >= 1) & (position <= lengths.unsqueeze(1))
        window, mask = tokens, in_prefix
    else:
        if prefix_len < 1:
            raise ValueError(f"prefix_len must be >= 1, got {prefix_len}")
        keep = lengths >= prefix_len
        window = tokens[:, 1:prefix_len + 1]                          # (N, i)
        mask = torch.ones_like(window, dtype=torch.bool)

    window, mask = window[keep], mask[keep]
    if window.size(0) == 0:
        raise ValueError(f"no sequence is long enough for prefix_len={prefix_len}")

    is_residue = (window >= FIRST_RESIDUE) & mask                     # (n, w) bool
    residue_idx = (window - FIRST_RESIDUE).clamp(min=0)               # (n, w)
    one_hot = torch.nn.functional.one_hot(residue_idx, NUM_AA) * is_residue.unsqueeze(-1)
    counts = one_hot.sum(dim=1).double()                              # (n, 20)
    frequencies = counts / counts.sum(dim=1, keepdim=True).clamp(min=1.0)
    return frequencies.numpy(), labels[keep].numpy()


def _fit_softmax_regression(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, *,
                            num_classes: int, max_iter: int) -> np.ndarray:
    # multinomial logistic regression by LBFGS
    # returns (n_eval, num_classes) probabilities

    features = torch.from_numpy(x_train).double()                 # (n, 20)
    targets = torch.from_numpy(y_train).long()                    # (n,)
    weight = torch.zeros(num_classes, features.size(1), dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(num_classes, dtype=torch.float64, requires_grad=True)

    optimiser = torch.optim.LBFGS([weight, bias], max_iter=max_iter, history_size=20,
                                  tolerance_grad=1e-12, tolerance_change=1e-16,
                                  line_search_fn="strong_wolfe")

    def closure() -> Tensor:
        optimiser.zero_grad()
        logits = features @ weight.T + bias                       # (n, C)
        loss = (F.cross_entropy(logits, targets, reduction="sum")
                + weight.pow(2).sum() / (2.0 * INVERSE_PENALTY))
        loss.backward()
        return loss

    optimiser.step(closure)

    with torch.inference_mode():
        logits = torch.from_numpy(x_eval).double() @ weight.detach().T + bias.detach()
        return F.softmax(logits, dim=1).numpy()                   # (n_eval, C)


def composition_baseline(train: ProteinDataset, evaluate: ProteinDataset, *, seed: int = 0, max_iter: int = 500, log=print) -> pd.DataFrame:
    # baseline: residue composition -> family
    
    num_classes = len(train.fam_to_idx)
    if num_classes != len(evaluate.fam_to_idx):
        raise ValueError("train and evaluate disagree on the number of families")

    bins: list[int | None] = [*PREFIX_LENGTHS, None]
    longest = min(max(train.lengths), max(evaluate.lengths))
    rows = []
    for prefix_len in bins:
        if prefix_len is not None and prefix_len > longest:
            # this bin holds no sequence in this split, so there's nothing to fit
            log(f"  bin {prefix_len:>5} | no sequence is that long (max {longest}), skipping")
            continue
        x_train, y_train = prefix_composition(train, prefix_len)
        x_eval, y_eval = prefix_composition(evaluate, prefix_len)
        probs = _fit_softmax_regression(x_train, y_train, x_eval, num_classes=num_classes, max_iter=max_iter) # (n, C)
        label = FULL_BIN if prefix_len is None else str(prefix_len)
        row = dict(bin_kind="absolute", bin=label, n=int(len(y_eval)), n_train=int(len(y_train)),
                   **prob_metrics(probs, y_eval, num_classes=num_classes))
        rows.append(row)
        log(f"  bin {label:>5} | n {row['n']:5d} | acc {row['accuracy']:.4f}"
            f" | macro-F1 {row['macro_f1']:.4f} | p_true {row['mean_p_true']:.4f}")

    return pd.DataFrame(rows, columns=["bin_kind", "bin", "n", "n_train", *METRIC_COLUMNS])


__all__ = ["FULL_BIN", "METRIC_COLUMNS", "N_RELATIVE_BINS", "PREFIX_LENGTHS", "composition_baseline",
           "confusion_counts", "head_probabilities", "per_class_f1", "per_class_recall",
           "prefix_composition", "prefix_metrics", "prob_metrics"]
