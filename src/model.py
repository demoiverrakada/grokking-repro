"""
A 1-layer, attention-only-ish transformer for modular addition, written from
scratch to match Nanda et al. (2023), "Progress Measures for Grokking via
Mechanistic Interpretability" (arXiv:2301.05217).

Architecture choices from the paper:
  - 1 transformer layer
  - d_model = 128, 4 heads (head dim 32), d_mlp = 512, ReLU
  - NO LayerNorm
  - learned positional embeddings
  - embedding and unembedding matrices are NOT tied

Sequence format is "a b =" (3 tokens). We read the logits at the final
position and predict (a + b) mod p.

Deliberately hand-rolled (not TransformerLens / not Nanda's Colab) so the
implementation is our own and every tensor is inspectable for the later
Fourier analysis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_ctx: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # Per-head projections stored as single (d_model, d_model) matrices.
        self.W_Q = nn.Parameter(torch.empty(d_model, d_model))
        self.W_K = nn.Parameter(torch.empty(d_model, d_model))
        self.W_V = nn.Parameter(torch.empty(d_model, d_model))
        self.W_O = nn.Parameter(torch.empty(d_model, d_model))
        for w in (self.W_Q, self.W_K, self.W_V, self.W_O):
            nn.init.normal_(w, std=1.0 / (d_model ** 0.5))

        # Causal mask (matches the standard decoder setup).
        mask = torch.tril(torch.ones(n_ctx, n_ctx))
        self.register_buffer("mask", mask)

    def forward(self, x):  # x: (batch, seq, d_model)
        b, s, d = x.shape
        h, dh = self.n_heads, self.d_head

        q = (x @ self.W_Q).view(b, s, h, dh).transpose(1, 2)  # (b, h, s, dh)
        k = (x @ self.W_K).view(b, s, h, dh).transpose(1, 2)
        v = (x @ self.W_V).view(b, s, h, dh).transpose(1, 2)

        scores = (q @ k.transpose(-1, -2)) / (dh ** 0.5)      # (b, h, s, s)
        scores = scores.masked_fill(self.mask[:s, :s] == 0, float("-inf"))
        attn = scores.softmax(dim=-1)

        z = attn @ v                                           # (b, h, s, dh)
        z = z.transpose(1, 2).reshape(b, s, d)                 # (b, s, d_model)
        return z @ self.W_O


class MLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.W_in = nn.Parameter(torch.empty(d_model, d_mlp))
        self.W_out = nn.Parameter(torch.empty(d_mlp, d_model))
        nn.init.normal_(self.W_in, std=1.0 / (d_model ** 0.5))
        nn.init.normal_(self.W_out, std=1.0 / (d_mlp ** 0.5))

    def forward(self, x):
        return F.relu(x @ self.W_in) @ self.W_out


class GrokkingTransformer(nn.Module):
    def __init__(self, p: int = 113, d_model: int = 128, n_heads: int = 4,
                 d_mlp: int = 512, n_ctx: int = 3):
        super().__init__()
        self.p = p
        self.d_vocab = p + 1          # p numbers + the "=" token
        self.n_ctx = n_ctx

        self.W_E = nn.Parameter(torch.empty(self.d_vocab, d_model))
        self.W_pos = nn.Parameter(torch.empty(n_ctx, d_model))
        nn.init.normal_(self.W_E, std=1.0 / (d_model ** 0.5))
        nn.init.normal_(self.W_pos, std=1.0 / (d_model ** 0.5))

        self.attn = Attention(d_model, n_heads, n_ctx)
        self.mlp = MLP(d_model, d_mlp)

        # Untied unembedding.
        self.W_U = nn.Parameter(torch.empty(d_model, self.d_vocab))
        nn.init.normal_(self.W_U, std=1.0 / (d_model ** 0.5))

    def forward(self, tokens):  # tokens: (batch, seq) long
        x = self.W_E[tokens] + self.W_pos[None, : tokens.shape[1]]
        x = x + self.attn(x)     # residual, no LayerNorm
        x = x + self.mlp(x)      # residual, no LayerNorm
        logits = x @ self.W_U    # (batch, seq, d_vocab)
        return logits            # caller reads the final position
