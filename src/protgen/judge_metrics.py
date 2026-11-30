
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor

from protgen.data import AA, FAMILIES
from protgen.models.classifier import FamilyHead
from protgen.sampling import BOS, EOS, PAD, VOCAB
from protgen.training import resolve_device

GUIDE_COLUMN = "p_target_guide"
JUDGE_COLUMN = "p_target_judge"
ARGMAX_COLUMN = "argmax_judge"
GAP_COLUMN = "gap_a_minus_b"
CELL_KEYS = ("target_family", "lam", "w", "seed")


def encode_residues(sequences: list[str], *, max_length: int | None = None) -> tuple[Tensor, Tensor]:
    # residue strings -> ((N, W) token ids, (N,) residue lengths)
    if not sequences:
        raise ValueError("no sequences to encode")
    lengths = [len(sequence) for sequence in sequences]
    if min(lengths) < 1:
        raise ValueError(f"every sequence needs at least one residue, got min length {min(lengths)}")
    width = (max_length if max_length is not None else max(lengths) + 2)
    if width < max(lengths) + 1:
        # position L must exist since that is the one that the judge is read at
        raise ValueError(f"max_length={width} cannot hold a {max(lengths)}-residue sequence")

    tokens = torch.full((len(sequences), width), PAD, dtype=torch.long)
    tokens[:, 0] = BOS
    residues = set(AA)
    for row, sequence in enumerate(sequences):
        unknown = set(sequence) - residues
        if unknown:
            raise ValueError(f"sequence {row} carries non-residue characters {sorted(unknown)}")
        tokens[row, 1:len(sequence) + 1] = torch.tensor([VOCAB[r] for r in sequence], dtype=torch.long)
        if len(sequence) + 1 < width:
            tokens[row, len(sequence) + 1] = EOS
    return tokens, torch.tensor(lengths, dtype=torch.long)


@torch.no_grad()
def judge_probabilities(head: FamilyHead, backbone: torch.nn.Module, sequences: list[str], *,
                        device: str | torch.device | None = None, batch_size: int = 256) -> np.ndarray:
    # (N, C) p_B(y | x_1:L), read at the last residue position of each sequence
    device = resolve_device(device)
    tokens, lengths = encode_residues(sequences)
    head = head.to(device)
    backbone = backbone.to(device)
    features = getattr(backbone, "features", None)
    if not callable(features):
        raise TypeError("backbone must provide callable features")
    was_training_head, was_training_backbone = head.training, backbone.training
    head.eval()
    backbone.eval()
    chunks = []
    try:
        with torch.inference_mode():
            for start in range(0, tokens.size(0), batch_size):
                batch = tokens[start:start + batch_size].to(device)
                batch_lengths = lengths[start:start + batch_size].to(device)
                h = features(batch)
                if not isinstance(h, Tensor):
                    raise TypeError("backbone features must return a tensor")
                index = batch_lengths.view(-1, 1, 1).expand(-1, 1, h.size(-1))
                h_at_l = h.gather(1, index).squeeze(1)
                logits = head(h_at_l)
                chunks.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
    finally:
        head.train(was_training_head)
        backbone.train(was_training_backbone)
    return np.concatenate(chunks, axis=0)


@torch.no_grad()
def sequence_nll(backbone: torch.nn.Module, sequences: list[str], *,
                 device: str | torch.device | None = None, batch_size: int = 256) -> np.ndarray:
    # (N,) mean NLL per residue under the unguided p_theta, which shows how far guidance pushed the samples
    device = resolve_device(device)
    tokens, lengths = encode_residues(sequences)
    backbone = backbone.to(device)
    was_training = backbone.training
    backbone.eval()
    out = []
    try:
        with torch.inference_mode():
            for start in range(0, tokens.size(0), batch_size):
                batch = tokens[start:start + batch_size].to(device)
                batch_lengths = lengths[start:start + batch_size].to(device)
                logits = backbone(batch)[:, :-1]
                target = batch[:, 1:]
                nll = F.cross_entropy(logits.transpose(1, 2).float(), target, reduction="none")
                position = torch.arange(nll.size(1), device=device)[None, :]
                # position t scores the token at t+1, so residues 1..L are t = 0..L-1
                scored = position < batch_lengths[:, None]
                total = (nll * scored).sum(dim=1) / scored.sum(dim=1).clamp(min=1)
                out.append(total.cpu().numpy())
    finally:
        backbone.train(was_training)
    return np.concatenate(out, axis=0)


def score_sequences(frame: pd.DataFrame, head: FamilyHead, backbone: torch.nn.Module, *,
                    target_family: str | None = None, families: tuple[str, ...] = FAMILIES,
                    device: str | torch.device | None = None, batch_size: int = 256,
                    with_nll: bool = False) -> pd.DataFrame:
    # one row per generated sequence, with the judge's full posterior added
    if "sequence" not in frame.columns:
        raise ValueError(f"frame needs a `sequence` column, has {list(frame.columns)}")
    if target_family is None:
        if "target_family" not in frame.columns:
            raise ValueError("no target_family column and no target_family argument")
        if frame.target_family.nunique() != 1:
            raise ValueError(f"frame mixes target families {sorted(frame.target_family.unique())}; pass target_family= explicitly")
        target_family = str(frame.target_family.iloc[0])
    if target_family not in families:
        raise ValueError(f"target_family must be one of {list(families)}, got {target_family!r}")

    sequences = [str(s) for s in frame.sequence]
    probs = judge_probabilities(head, backbone, sequences, device=device, batch_size=batch_size)
    if probs.shape[1] != len(families):
        raise ValueError(f"judge returned {probs.shape[1]} classes, expected {len(families)}")

    scored = frame.copy()
    scored["length"] = [len(s) for s in sequences]
    for index, name in enumerate(families):
        scored[f"p_judge_{name}"] = probs[:, index]
    target_index = families.index(target_family)
    scored["target_family"] = target_family
    scored[JUDGE_COLUMN] = probs[:, target_index]
    scored[ARGMAX_COLUMN] = [families[i] for i in probs.argmax(axis=1)]
    scored["judge_correct"] = scored[ARGMAX_COLUMN] == target_family
    if GUIDE_COLUMN in scored.columns:
        scored[GAP_COLUMN] = scored[GUIDE_COLUMN] - scored[JUDGE_COLUMN]
    if with_nll:
        scored["nll_theta"] = sequence_nll(backbone, sequences, device=device, batch_size=batch_size)
    return scored


def cell_metrics(scored: pd.DataFrame, *, keys: tuple[str, ...] = CELL_KEYS) -> pd.DataFrame:
    # one row per (target_family, lam, seed), which correspomnds to the cell the sweep was generated in
    present = [key for key in keys if key in scored.columns]
    if not present:
        raise ValueError(f"none of {list(keys)} is a column of the frame")
    rows = []
    for values, group in scored.groupby(list(present), sort=True):
        values = values if isinstance(values, tuple) else (values,)
        row: dict[str, object] = dict(zip(present, values))
        row["n"] = int(len(group))
        row["mean_p_judge"] = float(group[JUDGE_COLUMN].mean())
        row["argmax_rate"] = float(group["judge_correct"].mean())
        if GUIDE_COLUMN in group.columns:
            row["mean_p_guide"] = float(group[GUIDE_COLUMN].mean())
            row["gap"] = row["mean_p_guide"] - row["mean_p_judge"]
        if "length" in group.columns:
            row["mean_length"] = float(group["length"].mean())
        if "truncated" in group.columns:
            row["truncated_rate"] = float(group["truncated"].astype(bool).mean())
        if "nll_theta" in group.columns:
            row["mean_nll_theta"] = float(group["nll_theta"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def gap_vs_lam(cells: pd.DataFrame, *, columns: tuple[str, ...] = ("mean_p_guide", "mean_p_judge", "gap"),
               by: tuple[str, ...] = ("target_family", "lam")) -> pd.DataFrame:
    # mean +- std over sampling seeds, one row per (family, lam)
    missing = [c for c in (*by, *columns) if c not in cells.columns]
    if missing:
        raise ValueError(f"cells is missing {missing}")
    grouped = cells.groupby(list(by), sort=True)[list(columns)]
    out = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_std"))
    out["n_seeds"] = cells.groupby(list(by), sort=True).size()
    return out.reset_index()


__all__ = ["ARGMAX_COLUMN", "CELL_KEYS", "GAP_COLUMN", "GUIDE_COLUMN", "JUDGE_COLUMN",
           "cell_metrics", "encode_residues", "gap_vs_lam", "judge_probabilities",
           "score_sequences", "sequence_nll"]
