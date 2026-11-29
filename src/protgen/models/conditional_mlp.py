"""MLP with class conditioning for classifier-free guidance."""

import torch
import torch.nn.functional as F
from torch import nn

from protgen.data import AA

NUM_AA = len(AA)
FIRST_RESIDUE = 3  # ids 0-2 are <PAD>, <BOS>, <EOS>


def one_hot_context(windows):
    """(..., context) token ids -> (..., context * 20) one-hot. Specials become zero blocks."""
    is_residue = windows >= FIRST_RESIDUE
    residue_idx = (windows - FIRST_RESIDUE).clamp(min=0)
    one_hot = F.one_hot(residue_idx, NUM_AA) * is_residue.unsqueeze(-1)
    return one_hot.flatten(start_dim=-2).float()


class ConditionalMLP(nn.Module):
    def __init__(self, vocab_size, num_classes=3, context=16, hidden_dim=256, 
                 num_layers=2, dropout=0.1, label_dropout=0.15):
        super().__init__()
        self.context = context
        self.label_dropout = label_dropout
        
        # Class embedding
        self.class_embed = nn.Embedding(num_classes, context * NUM_AA)
        
        # MLP layers: one-hot context + class embedding → hidden layers → vocab logits
        in_dim = context * NUM_AA * 2  # context one-hot + class embedding concatenated
        layers = []
        for _ in range(num_layers):
            layers += [nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, vocab_size))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x, y=None):
        """Forward pass. If y is None, class embedding is zeroed (unconditional).
        
        During training with label_dropout, class embedding is randomly dropped,
        so the model learns both conditional and unconditional generation.
        """
        # left-pad so early positions still get a full window
        padded = F.pad(x, (self.context - 1, 0), value=0)
        windows = padded.unfold(dimension=1, size=self.context, step=1)  # (B, T, context)
        tok_feat = one_hot_context(windows)  # (B, T, context * NUM_AA)
        
        B, T, _ = tok_feat.shape
        
        # Class embedding, with labeled dropout
        if y is not None:
            class_emb = self.class_embed(y)  # (B, context * NUM_AA)
            if self.training and self.label_dropout > 0.0:
                mask = torch.bernoulli(torch.full((B, 1), 1.0 - self.label_dropout, 
                                                   device=y.device))
                class_emb = class_emb * mask
            # Expand class embedding to all timesteps
            class_emb = class_emb.unsqueeze(1).expand(B, T, -1)
        else:
            class_emb = torch.zeros(B, T, self.context * NUM_AA, 
                                   device=x.device, dtype=tok_feat.dtype)
        
        # Concatenate token features and class embedding
        combined = torch.cat([tok_feat, class_emb], dim=-1)  # (B, T, context * NUM_AA * 2)
        
        return self.net(combined)  # (B, T, vocab_size)
