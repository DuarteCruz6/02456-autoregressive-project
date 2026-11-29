"""RNN with class conditioning for classifier-free guidance."""

from torch import nn
import torch

CELLS = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}


class ConditionalRNNLM(nn.Module):
    def __init__(self, vocab_size, num_classes=3, cell="gru", embed_dim=128, hidden_dim=256,
                 num_layers=2, dropout=0.1, label_dropout=0.15):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.label_dropout = label_dropout
        
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.class_embed = nn.Embedding(num_classes, embed_dim)
        
        if cell not in CELLS:
            raise ValueError(f"cell must be one of {list(CELLS)}, got {cell!r}")
        
        # Input to RNN: concatenated token + class embedding
        rnn_input_dim = embed_dim * 2
        self.rnn = CELLS[cell](
            rnn_input_dim, hidden_dim, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, x, y=None):
        """Forward pass. If y is None, class embedding is zeroed (unconditional).
        
        During training with label_dropout, class embedding is randomly dropped,
        so the model learns both conditional and unconditional generation.
        """
        B, T = x.shape
        
        # Token embedding
        tok_emb = self.embed(x)  # (B, T, embed_dim)
        
        # Class embedding, with labeled dropout
        if y is not None:
            class_emb = self.class_embed(y)  # (B, embed_dim)
            if self.training and self.label_dropout > 0.0:
                mask = torch.bernoulli(torch.full((B, 1), 1.0 - self.label_dropout, 
                                                   device=y.device))
                class_emb = class_emb * mask
            class_emb = class_emb.unsqueeze(1).expand(B, T, -1)
        else:
            class_emb = torch.zeros(B, T, self.embed(torch.tensor(0)).shape[-1], 
                                    device=x.device, dtype=tok_emb.dtype)
        
        # Concatenate token and class embeddings
        combined = torch.cat([tok_emb, class_emb], dim=-1)  # (B, T, embed_dim * 2)
        
        # RNN forward
        out, _ = self.rnn(combined)
        return self.head(self.drop(out))  # (B, T, vocab_size)
