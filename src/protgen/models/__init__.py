"""All models take token ids (B, T) and return logits (B, T, vocab_size)."""

from .mlp import MLPLM
from .rnn import RNNLM
from .transformer import TransformerLM
from .conditional_mlp import ConditionalMLP
from .conditional_rnn import ConditionalRNNLM
from .conditional_transformer import ConditionalTransformerLM

MODEL_NAMES = ["mlp", "rnn", "gru", "lstm", "transformer"]
CONDITIONAL_MODEL_NAMES = ["conditional_mlp", "conditional_rnn", "conditional_gru", 
                           "conditional_lstm", "conditional_transformer"]


def build_model(name, vocab_size, **kwargs):
    """Build a language model by name.
    
    Phase 1 models: mlp, rnn, gru, lstm, transformer
    Phase 3 models: conditional_mlp, conditional_rnn, conditional_gru, conditional_lstm, conditional_transformer
    """
    if name == "mlp":
        return MLPLM(vocab_size, **kwargs)
    if name == "transformer":
        return TransformerLM(vocab_size, **kwargs)
    if name == "conditional_mlp":
        return ConditionalMLP(vocab_size, **kwargs)
    if name in ["conditional_rnn", "conditional_gru", "conditional_lstm"]:
        cell = name.replace("conditional_", "")
        return ConditionalRNNLM(vocab_size, cell=cell, **kwargs)
    if name == "conditional_transformer":
        return ConditionalTransformerLM(vocab_size, **kwargs)
    return RNNLM(vocab_size, cell=name, **kwargs)


__all__ = ["MODEL_NAMES", "CONDITIONAL_MODEL_NAMES", "MLPLM", "RNNLM", "TransformerLM",
           "ConditionalMLP", "ConditionalRNNLM", "ConditionalTransformerLM", "build_model"]

