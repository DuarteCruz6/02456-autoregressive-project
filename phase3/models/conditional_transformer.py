"""Transformer with class conditioning for classifier-free guidance."""

import torch
from torch import nn


class ConditionalTransformerLM(nn.Module):
    def __init__(self, vocab_size, num_classes=3, d_model=256, num_heads=4, num_layers=2,
                 dropout=0.1, label_dropout=0.15, max_len=129):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.d_model = d_model
        self.max_len = max_len
        self.label_dropout = label_dropout
        
        self.tok_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)
        self.class_embed = nn.Embedding(num_classes, d_model)
        
        self.drop = nn.Dropout(dropout)
        
        # Transformer decoder-only with causal masking
        layer = nn.TransformerEncoderLayer(
            d_model, num_heads, dim_feedforward=4 * d_model, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
    
    def forward(self, x, y=None):
        """Forward pass. If y is None, class embedding is zeroed (unconditional).
        
        During training with label_dropout, class embedding is randomly dropped,
        so the model learns both conditional and unconditional generation.
        """
        B, T = x.shape
        
        if T > self.max_len:
            raise ValueError(f"sequence length {T} exceeds max_len {self.max_len}")
        
        # Token embeddings
        tok_emb = self.tok_embed(x)  # (B, T, d_model)
        
        # Positional embeddings
        pos = torch.arange(T, device=x.device)
        pos_emb = self.pos_embed(pos)  # (T, d_model)
        
        # Class embedding, with labeled dropout
        if y is not None:
            class_emb = self.class_embed(y)  # (B, d_model)
            if self.training and self.label_dropout > 0.0:
                mask = torch.bernoulli(torch.full((B, 1), 1.0 - self.label_dropout, 
                                                   device=y.device))
                class_emb = class_emb * mask
            class_emb = class_emb.unsqueeze(1).expand(B, T, -1)
        else:
            class_emb = torch.zeros(B, T, self.d_model, device=x.device, dtype=tok_emb.dtype)
        
        # Combine embeddings: token + positional + class
        h = self.drop(tok_emb + pos_emb + class_emb)
        
        # Causal mask (position i only sees positions < i)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        
        # Transformer forward
        h = self.blocks(h, mask=mask, is_causal=True)
        
        # Output logits
        return self.head(self.norm(h))  # (B, T, vocab_size)
