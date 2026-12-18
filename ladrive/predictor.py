"""World-action predictor: a spatiotemporal diffusion transformer over scene latents and ego actions.

Each feature step (frame) holds H*W visual tokens plus one action token. Every block applies, in order,
  * temporal attention: each of the H*W+1 per-frame positions attends to the same position in all frames,
  * spatial attention: the tokens of one frame attend to each other,
  * a SwiGLU feed-forward,
all modulated (adaLN) by the flow time and the ego status. A single adaLN projection is shared by all blocks.

Readout mask (spatial attention): the action token reads all visual tokens of its frame, but no visual token
reads the action token, so forecasting the scene does not depend on the actions.

Action input/output (`action_io`):
  * "separate" (paper): the action tokens arrive already at the transformer width (the caller's MLP embeds
    them) and leave through their own RMSNorm + adaLN, without a linear layer (the caller's MLP decodes them).
  * "shared": the action token is a `token_dim` vector that goes through the same input/output linear layers
    as the visual tokens.
"""
import einops
import torch
import torch.nn as nn

from .layers import Attention, FeedForward, RMSNorm, TimestepEmbedder, modulate, rope_angles


class PredictorBlock(nn.Module):
    def __init__(self, dim, heads, mlp_dim, dropout):
        super().__init__()
        self.norm_t, self.attn_t = RMSNorm(dim, bias=False), Attention(dim, heads, dropout)      # temporal
        self.norm_s, self.attn_s = RMSNorm(dim, bias=False), Attention(dim, heads, dropout)      # spatial
        self.norm_ff, self.ff = RMSNorm(dim, bias=False), FeedForward(dim, mlp_dim, dropout)

    def forward(self, x, b, t, n, mod, rope_s, rope_t, spatial_mask):
        """x: [b, t*n, d]; mod: the 9 adaLN tensors (temporal, spatial, ff) x (shift, scale, gate)."""
        sh_t, sc_t, g_t, sh_s, sc_s, g_s, sh_ff, sc_ff, g_ff = mod
        x = einops.rearrange(x, 'b (t n) c -> (b n) t c', t=t, n=n)
        x = x + g_t * self.attn_t(modulate(self.norm_t(x), sh_t, sc_t), rope=rope_t)
        x = einops.rearrange(x, '(b n) t c -> (b t) n c', b=b, n=n)
        x = x + g_s * self.attn_s(modulate(self.norm_s(x), sh_s, sc_s), rope=rope_s, mask=spatial_mask)
        x = einops.rearrange(x, '(b t) n c -> b (t n) c', b=b, t=t)
        return x + g_ff * self.ff(modulate(self.norm_ff(x), sh_ff, sc_ff))


class FinalLayer(nn.Module):
    """adaLN-modulated RMSNorm followed by a linear projection to the latent width."""

    def __init__(self, hidden_dim, out_dim):
        super().__init__()
        self.norm = RMSNorm(hidden_dim)
        self.linear = nn.Linear(hidden_dim, out_dim)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim))

    def forward(self, x, cond):
        shift, scale = self.adaLN(cond).chunk(2, dim=-1)                              # [b, 1, d] each
        return self.linear(modulate(self.norm(x), shift, scale))


class Predictor(nn.Module):
    def __init__(self, token_dim=256, hidden_dim=1152, depth=12, heads=8, dropout=0.1,
                 readout_mask=True, action_io="separate"):
        super().__init__()
        assert action_io in ("separate", "shared"), action_io
        self.readout_mask, self.action_io = readout_mask, action_io
        head_dim = hidden_dim // heads
        # 3D RoPE layout (time, rows, columns), about one third of the head each. Spatial attention uses only the
        # row/column part (time position 0), temporal attention only the time part (row/column position 0).
        d_hw = head_dim // 6 * 2
        self.rope_dims = (head_dim - 2 * d_hw, d_hw, d_hw)

        self.t_embedder = TimestepEmbedder(hidden_dim)
        self.fc_in = nn.Linear(token_dim, hidden_dim)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 9 * hidden_dim))     # shared by all blocks
        self.blocks = nn.ModuleList([PredictorBlock(hidden_dim, heads, 4 * hidden_dim, dropout) for _ in range(depth)])
        self.fc_out = FinalLayer(hidden_dim, token_dim)
        if action_io == "separate":
            self.act_norm = RMSNorm(hidden_dim)
            self.act_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim))
        self._init_weights()

    def _init_weights(self):
        self.fc_in.weight.data.normal_(std=0.02)
        zero = [self.adaLN[-1], self.fc_out.adaLN[-1]] + ([self.act_adaLN[-1]] if self.action_io == "separate" else [])
        for layer in zero:                                                             # adaLN-zero
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, vid_tokens, act_tokens, t, ego_cond):
        """vid_tokens [b, T, h, w, token_dim]; act_tokens [b, T, hidden_dim] ("separate") or [b, T, token_dim]
        ("shared"); t [b] flow time of the future frames; ego_cond [b, 1, hidden_dim].
        Returns (vid_pred [b, T, h, w, token_dim], act_pred [b, T, hidden_dim or token_dim])."""
        b, T, h, w, _ = vid_tokens.shape
        hw, n = h * w, h * w + 1
        cond = self.t_embedder(t) + ego_cond                                           # [b, 1, d]

        vid = einops.rearrange(vid_tokens, 'b t h w c -> b t (h w) c')
        if self.action_io == "separate":
            xv = self.fc_in(vid)
            x = torch.cat([xv, act_tokens.unsqueeze(2).to(xv.dtype)], dim=2)
        else:
            x = self.fc_in(torch.cat([vid, act_tokens.unsqueeze(2)], dim=2))
        x = einops.rearrange(x, 'b t n c -> b (t n) c')

        dev = x.device
        rope_s = rope_angles((1, h, w), self.rope_dims, dev)                          # [hw, dh]
        rope_s = torch.cat([rope_s, torch.zeros_like(rope_s[:1])], dim=0)             # action token: no rotation
        rope_t = rope_angles((T, 1, 1), self.rope_dims, dev)                          # [T, dh]
        mask = None
        if self.readout_mask:
            mask = torch.ones(n, n, dtype=torch.bool, device=dev)                     # mask[i, j]: query i may read key j
            mask[:hw, hw] = False                                                     # visual tokens never read the action

        sh_t, sc_t, g_t, sh_s, sc_s, g_s, sh_ff, sc_ff, g_ff = self.adaLN(cond).chunk(9, dim=-1)
        # spatial attention runs on (b T) n c, temporal attention on (b n) T c: repeat the modulation accordingly
        rep_t = lambda v: einops.repeat(v, 'b 1 d -> (b n) 1 d', n=n)
        rep_s = lambda v: einops.repeat(v, 'b 1 d -> (b t) 1 d', t=T)
        mod = (rep_t(sh_t), rep_t(sc_t), rep_t(g_t), rep_s(sh_s), rep_s(sc_s), rep_s(g_s), sh_ff, sc_ff, g_ff)
        for blk in self.blocks:
            x = blk(x, b, T, n, mod, rope_s, rope_t, mask)

        x = einops.rearrange(x, 'b (t n) c -> b t n c', t=T, n=n)
        if self.action_io == "separate":
            shift, scale = self.act_adaLN(cond).chunk(2, dim=-1)
            act_pred = modulate(self.act_norm(x[:, :, hw]), shift, scale)            # [b, T, hidden]
            vid = self.fc_out(einops.rearrange(x[:, :, :hw], 'b t n c -> b (t n) c'), cond)
            vid_pred = einops.rearrange(vid, 'b (t h w) c -> b t h w c', t=T, h=h, w=w)
        else:
            x = einops.rearrange(self.fc_out(einops.rearrange(x, 'b t n c -> b (t n) c'), cond), 'b (t n) c -> b t n c', n=n)
            vid_pred = einops.rearrange(x[:, :, :hw], 'b t (h w) c -> b t h w c', h=h, w=w)
            act_pred = x[:, :, hw]
        return vid_pred, act_pred
