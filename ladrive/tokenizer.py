"""Feature tokenizer: compresses the frozen VFM features of one feature step into a compact latent grid.

encode: [B, N, D_f] standardised VFM features -> [B, N, C] latents (C = bottleneck_dim), normalised by a
        BatchNorm without affine parameters so the latents match the unit-variance flow-matching noise.
decode: [B, N, C] -> [B, N, D_f] reconstructed (standardised) features.

Both directions are a linear projection, a few transformer blocks (2D RoPE over the patch grid, QK norm,
SwiGLU) and a final RMSNorm + linear projection. The tokenizer is trained jointly with the predictor.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import RMSNorm, apply_rope, rope_angles


class TokenizerAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.q_norm = RMSNorm(dim // heads, bias=False)
        self.k_norm = RMSNorm(dim // heads, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, rope):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, rope), apply_rope(k, rope)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden_dim)
        self.w3 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class TokenizerBlock(nn.Module):
    """Pre-norm transformer block (RMSNorm, attention with QK norm and RoPE, SwiGLU MLP with ratio 4)."""

    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = RMSNorm(dim, bias=False)
        self.attn = TokenizerAttention(dim, heads)
        self.norm2 = RMSNorm(dim, bias=False)
        self.mlp = SwiGLU(dim, int(2 / 3 * int(dim * 4.0)))

    def forward(self, x, rope):
        x = x + self.attn(self.norm1(x), rope)
        return x + self.mlp(self.norm2(x))


class Tokenizer(nn.Module):
    def __init__(self, feat_dim, bottleneck_dim=256, hidden_dim=1536, layers=2, heads=6, grid=(16, 32)):
        super().__init__()
        self.grid = tuple(grid)
        self.latent_dim = bottleneck_dim
        head_dim = hidden_dim // heads
        self.rope_dims = (head_dim // 2, head_dim // 2)           # 2D RoPE: half of each head for rows, half for columns

        self.enc_in = nn.Linear(feat_dim, hidden_dim)
        self.enc_blocks = nn.ModuleList([TokenizerBlock(hidden_dim, heads) for _ in range(layers)])
        self.enc_norm = RMSNorm(hidden_dim, bias=False)
        self.enc_out = nn.Linear(hidden_dim, bottleneck_dim)
        self.norm = nn.BatchNorm1d(bottleneck_dim, affine=False)

        self.dec_in = nn.Linear(bottleneck_dim, hidden_dim)
        self.dec_blocks = nn.ModuleList([TokenizerBlock(hidden_dim, heads) for _ in range(layers)])
        self.dec_norm = RMSNorm(hidden_dim, bias=False)
        self.dec_out = nn.Linear(hidden_dim, feat_dim)

    def _rope(self, device):
        return rope_angles(self.grid, self.rope_dims, device)

    def encode(self, x):
        rope = self._rope(x.device)
        x = self.enc_in(x)
        for blk in self.enc_blocks:
            x = blk(x, rope)
        x = self.enc_out(self.enc_norm(x))                                           # [B, N, C]
        return self.norm(x.transpose(1, 2)).transpose(1, 2)                          # BatchNorm over C

    def decode(self, z):
        rope = self._rope(z.device)
        x = self.dec_in(z)
        for blk in self.dec_blocks:
            x = blk(x, rope)
        return self.dec_out(self.dec_norm(x))
