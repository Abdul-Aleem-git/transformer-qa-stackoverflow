"""
model.py
Decoder-only Transformer for domain-specific Question Answering.
Architecture based on "Attention Is All You Need" (Vaswani et al., 2017).

Author : Abdul Aleem
Roll No: MSDS25022
"""

import math
import torch
import torch.nn as nn


def scaled_dot_product_attention(Q, K, V, mask=None, dropout_fn=None):
    """
    Core attention:  softmax(Q K^T / sqrt(d_k)) * V
    Q, K, V : (batch, heads, seq, head_dim)
    """
    d_k    = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    weights = torch.softmax(scores, dim=-1)
    weights = torch.nan_to_num(weights, nan=0.0)
    if dropout_fn is not None:
        weights = dropout_fn(weights)
    return torch.matmul(weights, V), weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model  = d_model
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj  = nn.Linear(d_model, d_model,     bias=False)
        self.attn_drop = nn.Dropout(dropout)

    def _split(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, mask=None):
        B, T, _ = x.shape
        Q, K, V = self.qkv_proj(x).chunk(3, dim=-1)
        Q, K, V = self._split(Q), self._split(K), self._split(V)
        ctx, _  = scaled_dot_product_attention(Q, K, V, mask, self.attn_drop)
        ctx = ctx.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.out_proj(ctx)


class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


class PositionalEncoding(nn.Module):
    """
    Fixed sinusoidal encodings.
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe       = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1), :])


class DecoderBlock(nn.Module):
    """
    Pre-LayerNorm Transformer block:
      x → LN → MaskedMHA → residual → LN → FFN → residual
    """
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn  = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff    = FeedForwardNetwork(d_model, d_ff, dropout)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.drop(self.attn(self.norm1(x), mask))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class MiniTransformer(nn.Module):
    """
    Decoder-only Transformer for programming QA.
    ~8M parameters with default settings — trainable on CPU/Colab.
    """
    def __init__(
        self,
        vocab_size: int,
        d_model:    int   = 256,
        n_heads:    int   = 8,
        n_layers:   int   = 4,
        d_ff:       int   = 1024,
        max_len:    int   = 256,
        dropout:    float = 0.1,
        pad_idx:    int   = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len

        self.token_emb   = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_enc     = PositionalEncoding(d_model, max_len, dropout)
        self.blocks      = nn.ModuleList([
            DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])
        self.final_norm  = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size, bias=False)

        # weight tying — reduces parameters, improves LM quality
        self.output_proj.weight = self.token_emb.weight
        self._init_weights()
        print(f"[model] MiniTransformer ready — {self.count_params():,} trainable params")

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _causal_mask(self, T, device):
        return torch.tril(torch.ones(T, T, device=device)).unsqueeze(0).unsqueeze(0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        B, T   = token_ids.shape
        mask   = self._causal_mask(T, token_ids.device)
        x      = self.token_emb(token_ids) * math.sqrt(self.d_model)
        x      = self.pos_enc(x)
        for block in self.blocks:
            x  = block(x, mask)
        return self.output_proj(self.final_norm(x))

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
