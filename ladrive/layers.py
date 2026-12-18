"""Transformer building blocks shared by the tokenizer and the world-action predictor.

Everything here is a plain re-implementation of the blocks the released checkpoints were trained with;
the order of the floating-point operations is kept as it was, so a checkpoint gives the same outputs.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def modulate(x, shift, scale):
    """adaLN modulation."""
    return x * (1 + scale) + shift


class RMSNorm(nn.Module):
    """RMS normalisation over the last axis, with an optional learned scale (`weight`) and shift (`bias`)."""

    def __init__(self, dim: int, eps: float = 1e-5, weight: bool = True, bias: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if weight else None
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x):
        out = rms_norm(x, self.eps)
        if self.weight is not None:
            out = self.weight * out
        if self.bias is not None:
            out = out + self.bias
        return out


def rms_norm(x, eps: float = 1e-5):
    """Parameter-free RMS normalisation over the last axis, computed in float32."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).type_as(x)


# ------------------------------------------------------------------------------------------- rotary embeddings
def _rotate_half(x):
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x, angles):
    """Rotary embedding. x: [B, H, N, D] (heads before positions); angles: [N, D] (float32)."""
    cos = torch.cos(angles).to(x.dtype)
    sin = torch.sin(angles).to(x.dtype)
    x = x.transpose(1, 2)                                    # [B, N, H, D]
    x = x * cos[None, :, None] + _rotate_half(x) * sin[None, :, None]
    return x.transpose(1, 2)


def rope_angles(grid, dims, device):
    """Axial RoPE angles for a grid of positions.

    grid: number of positions per axis, e.g. (T, H, W). dims: rotary width given to each axis (even numbers,
    summing to the head dim). Each axis contributes dims[i] / 2 angles; the per-axis angles are concatenated and
    the whole block is repeated twice (the "rotate half" convention). Returns [prod(grid), sum(dims)] in float32.
    """
    parts = []
    for i, (n, d) in enumerate(zip(grid, dims)):
        freqs = 1.0 / (10000.0 ** (torch.arange(0, d, 2, device=device)[: d // 2].float() / d))
        ang = torch.outer(torch.arange(n, device=device).float(), freqs)          # [n, d/2]
        shape = [1] * len(grid) + [d // 2]
        shape[i] = n
        parts.append(ang.view(shape).expand(*grid, d // 2))
    emb = torch.cat(parts * 2, dim=-1)
    return emb.reshape(-1, emb.shape[-1]).float()


# ------------------------------------------------------------------------------------------- predictor blocks
class Attention(nn.Module):
    """Multi-head self-attention with per-head QK RMS normalisation and rotary embeddings."""

    def __init__(self, dim, heads, dropout=0.0):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.o = nn.Linear(dim, dim, bias=True)
        self.dropout = dropout

    def forward(self, x, rope=None, mask=None):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)   # each [B, h, N, dh]
        q, k = rms_norm(q).to(v), rms_norm(k).to(v)
        if rope is not None:
            q, k = apply_rope(q, rope), apply_rope(k, rope)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        return self.o(out.transpose(1, 2).reshape(B, N, C))


class FeedForward(nn.Module):
    """SwiGLU MLP. The hidden width is 2/3 of `hidden_dim`, rounded up to a multiple of 256."""

    def __init__(self, dim, hidden_dim, dropout=0.0, multiple_of=256):
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        self.w1 = nn.Linear(dim, hidden_dim)
        self.w2 = nn.Linear(hidden_dim, dim)
        self.w3 = nn.Linear(dim, hidden_dim)
        self.dropout = dropout

    def forward(self, x):
        x = F.silu(self.w1(x)) * self.w3(x)
        if self.dropout > 0 and self.training:
            x = F.dropout(x, self.dropout)
        return self.w2(x)


class TimestepEmbedder(nn.Module):
    """Sinusoidal embedding of the flow time t in [0, 1], followed by an MLP (DiT)."""

    def __init__(self, hidden_dim, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, t):
        """t: [B] -> [B, 1, hidden_dim]."""
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb)[:, None]


def mlp(in_dim, hidden_dim, out_dim):
    """Two-layer MLP with a SiLU (used for the action and ego-status embeddings)."""
    return nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, out_dim))
