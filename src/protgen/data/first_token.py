"""Vocabulary and input preparation for first-token CFG."""

import torch

from .make_data import FAMILIES, ProteinDataset


class FirstTokenDataset(ProteinDataset):
    def __init__(self, path_to_data):
        super().__init__(path_to_data)
        for token in (*[f"<{family}>" for family in FAMILIES], "<UNC>"):
            self.vocab[token] = len(self.vocab)

    @property
    def family_token_ids(self):
        return [self.vocab[f"<{family}>"] for family in FAMILIES]

    @property
    def null_token_id(self):
        return self.vocab["<UNC>"]


def condition_prefix(x, y, family_token_ids, null_token_id, label_dropout=0.0):
    if not 0.0 <= label_dropout <= 1.0:
        raise ValueError("label_dropout must be between 0 and 1")
    family_tokens = torch.tensor(family_token_ids, device=x.device, dtype=x.dtype)
    if y is None:
        prefix = torch.full((x.size(0),), null_token_id, device=x.device, dtype=x.dtype)
    else:
        prefix = family_tokens[y]
        if label_dropout:
            dropped = torch.rand(x.size(0), device=x.device) < label_dropout
            prefix = prefix.masked_fill(dropped, null_token_id)
    conditioned = x.clone()
    conditioned[:, 0] = prefix
    return conditioned
