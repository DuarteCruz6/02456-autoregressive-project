"""
the noisy family predictor p_phi(y | x_<=i) and its masked loss

    head = FamilyHead(backbone.hidden_size, num_classes=3, kind="linear")
    logits = head(backbone.features(x))         # (B, T, 3)
    loss, n_valid = head_loss(logits, y, length)
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

HEAD_KINDS = ("linear", "mlp")


class FamilyHead(nn.Module):
    # p_phi(y | x_<=i) from the frozen generator's hidden state
    
    # it is noisy by construction because it is trained on every prefix lenght and not only
    # on complete sequences. also, the backbone is the one that supplies the encoding, so that
    # theta is a subset of phi

    def __init__(self, hidden_size: int, num_classes: int = 3, *, kind: str = "linear", dropout: float = 0.1):
        super().__init__()
        if kind not in HEAD_KINDS:
            raise ValueError(f"kind must be one of {list(HEAD_KINDS)}, got {kind!r}")
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.kind = kind
        self.dropout = dropout
        if kind == "linear":
            # whatever accuracy it reaches is accuracy the frozen representation
            # already carries, which is the cleanest evidence for the PDF's theta-subset-of-phi
            self.net: nn.Module = nn.Linear(hidden_size, num_classes)
        else:
            self.net = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, num_classes),
            )

    def forward(self, h: Tensor) -> Tensor:
        if h.size(-1) != self.hidden_size:
            raise ValueError(f"expected last dim {self.hidden_size}, got {tuple(h.shape)}")
        return self.net(h)


def valid_positions(lengths: Tensor, seq_len: int) -> Tensor:
    # prefix positions the head is trained and queried on
    pos = torch.arange(seq_len, device=lengths.device)  # (seq_len,)
    return (pos >= 1) & (pos <= lengths.unsqueeze(1))   # (B, seq_len)


def head_loss(logits: Tensor, y: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
    # mean cross-entropy over valid prefix positions only
    
    if logits.dim() != 3:
        raise ValueError(f"logits must be (B, T, C), got {tuple(logits.shape)}")
    
    valid = valid_positions(lengths.to(logits.device), logits.size(1))   # (B, T) bool
    n_valid = valid.sum()
    if int(n_valid) == 0:
        raise ValueError("no valid prefix positions in this batch (all lengths are 0?)")
    
    # select instead of weight, since the padded rows are never passed to cross_entropy at all, so
    # whatever the frozen backbone produced there cannot move the loss by any amount
    picked = logits[valid]
    target = y.to(logits.device).unsqueeze(1).expand(-1, logits.size(1))[valid]
    loss = F.cross_entropy(picked, target, reduction="sum") / n_valid
    return loss, n_valid


__all__ = ["HEAD_KINDS", "FamilyHead", "head_loss", "valid_positions"]