"""All models take token ids (B, T) and return logits (B, T, vocab_size)."""

from .classifier import HEAD_KINDS, FamilyHead, head_loss, valid_positions
from .mlp import MLPLM
from .rnn import RNNLM
from .transformer import TransformerLM

MODEL_NAMES = ["mlp", "rnn", "gru", "lstm", "transformer"]


def build_model(name, vocab_size, **kwargs):
    if name == "mlp":
        return MLPLM(vocab_size, **kwargs)
    if name == "transformer":
        return TransformerLM(vocab_size, **kwargs)
    return RNNLM(vocab_size, cell=name, **kwargs)


def build_head(hidden_size: int, num_classes: int = 3, **kwargs) -> FamilyHead:
    return FamilyHead(hidden_size, num_classes, **kwargs)


__all__ = ["HEAD_KINDS", "MODEL_NAMES", "FamilyHead", "MLPLM", "RNNLM", "TransformerLM",
           "build_head", "build_model", "head_loss", "valid_positions"]
