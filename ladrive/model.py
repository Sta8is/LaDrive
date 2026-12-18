"""LaDrive world-action model: frozen VFM -> learned tokenizer -> world-action predictor (flow matching).

Time is counted in feature steps. With DINOv2 one step is one frame (0.5 s); with V-JEPA 2.1 one step is a
2-frame tubelet (1 s) and its action token carries the two actions of those frames (6 numbers).
The model sees 4 context frames (2 s) and predicts 8 future frames and actions (4 s) in one pass.

Actions are ego-motion deltas (dx, dy, dyaw) between consecutive frames, in the frame of the last context
frame. They are standardised with fixed navtrain statistics. The planned trajectory is their cumulative sum.

Flow matching (x-prediction): for flow time t in [0, 1] (t = 1 clean, t = 0 pure noise) the future latents
and actions are u_t = t * u + (1 - t) * noise, sharing one t. The context steps stay clean. The predictor
returns clean estimates; the loss is on the implied velocities (u - u_t) / (1 - t).
"""
import einops
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import FrozenVFM
from .layers import mlp
from .predictor import Predictor
from .tokenizer import Tokenizer

# Ego-motion deltas (dx, dy, dyaw) of the FUTURE frames over the full navtrain split; used to standardise
# every action (context and future). LaDrive+ (NAVSIM + PhysicalAI-AV) uses the same statistics.
ACTION_MEAN = [2.2253, 0.1094, 0.0101]
ACTION_STD = [1.4734, 0.6193, 0.0582]
# Ego status of the current frame (trainval logs).
EGO_VEL_MEAN, EGO_VEL_STD = [4.3256, -0.0260], [4.3024, 0.1190]
EGO_ACC_MEAN, EGO_ACC_STD = [-0.0004, 0.0068], [0.5567, 0.3781]

NUM_CONTEXT_FRAMES = 4
NUM_FUTURE_FRAMES = 8


class LaDriveModel(nn.Module):
    def __init__(
        self,
        backbone="dinov2",            # dinov2 | vjepa
        vjepa_ckpt=None,              # V-JEPA 2.1 ViT-L weights (vjepa2_1_vitl_dist_vitG_384.pt), training only
        load_vfm_weights=True,        # False: the VFM weights come from a LaDrive checkpoint
        feat_stats_path=None,         # per-channel mean/std of the VFM features (training only; stored in checkpoints)
        bottleneck_dim=256,           # tokenizer latent width C
        tokenizer_hidden_dim=1536,
        tokenizer_layers=2,
        tokenizer_heads=6,
        hidden_dim=1152,              # predictor width
        layers=12,                    # predictor blocks
        heads=8,
        dropout=0.1,
        action_io="separate",         # separate (paper) | shared, see predictor.py
        readout_mask=True,            # visual tokens do not read the action token
        past_action_dropout=0.5,      # training: probability of hiding all past actions of a sample
        action_hidden_dim=512,
        ego_hidden_dim=256,
        P_mean=-2.0,                  # flow time t = sigmoid(N(P_mean, P_std)) during training
        P_std=1.5,
    ):
        super().__init__()
        self.vfm = FrozenVFM(backbone, vjepa_ckpt=vjepa_ckpt, pretrained=load_vfm_weights)
        r = self.vfm.frames_per_step
        self.frames_per_step = r
        self.num_context = NUM_CONTEXT_FRAMES // r                         # context feature steps (4 or 2)
        self.num_future = NUM_FUTURE_FRAMES // r                           # future feature steps (8 or 4)
        self.action_dim = 3 * r                                            # numbers per action token
        self.P_mean, self.P_std = P_mean, P_std
        self.past_action_dropout = past_action_dropout
        self.action_io = action_io

        # Standardisation of the VFM features (stored in the checkpoint, loaded from a file for training).
        feat_dim = self.vfm.feat_dim
        mean, std = torch.zeros(feat_dim), torch.ones(feat_dim)
        if feat_stats_path:
            stats = torch.load(feat_stats_path, weights_only=False)
            mean, std = torch.as_tensor(stats["mean"]).float(), torch.as_tensor(stats["std"]).float()
            assert mean.shape == (feat_dim,), f"{feat_stats_path} has {mean.shape[0]} channels, the VFM gives {feat_dim}"
        self.register_buffer("feat_mean", mean)
        self.register_buffer("feat_std", std)
        self.register_buffer("action_mean", torch.tensor(ACTION_MEAN).repeat(r), persistent=False)
        self.register_buffer("action_std", torch.tensor(ACTION_STD).repeat(r), persistent=False)
        self.register_buffer("ego_mean", torch.tensor(EGO_VEL_MEAN + EGO_ACC_MEAN), persistent=False)
        self.register_buffer("ego_std", torch.tensor(EGO_VEL_STD + EGO_ACC_STD), persistent=False)

        self.tokenizer = Tokenizer(feat_dim, bottleneck_dim, tokenizer_hidden_dim, tokenizer_layers, tokenizer_heads,
                                   grid=self.vfm.grid)
        self.predictor = Predictor(bottleneck_dim, hidden_dim, layers, heads, dropout, readout_mask, action_io)

        # Actions: MLPs between the (standardised) action and the predictor token.
        act_tok = hidden_dim if action_io == "separate" else bottleneck_dim
        self.action_in = mlp(self.action_dim, action_hidden_dim, act_tok)
        self.action_out = mlp(act_tok, action_hidden_dim, self.action_dim)
        # Learned token that replaces all past action tokens of a sample (past-action dropout, training only).
        self.past_action_null = nn.Parameter(torch.randn(act_tok) * 0.02) if past_action_dropout > 0 else None
        # Ego status (driving command one-hot [4], velocity [2], acceleration [2]) -> adaLN condition.
        self.ego_embedder = mlp(4 + 2 + 2, ego_hidden_dim, hidden_dim)

    # ----------------------------------------------------------------------------------------- encoders
    def encode_frames(self, frames):
        """frames [B, F, 3, H, W] -> latents [B, T, h, w, C] and standardised VFM features [B*T, N, D_f]."""
        B = frames.shape[0]
        feats = (self.vfm(frames) - self.feat_mean) / self.feat_std
        z = self.tokenizer.encode(feats)
        h, w = self.vfm.grid
        return einops.rearrange(z, '(b t) (h w) c -> b t h w c', b=B, h=h, w=w), feats

    def normalize_actions(self, actions):
        """raw deltas [B, F, 3] -> standardised action tokens [B, F / r, 3r]."""
        actions = actions.reshape(actions.shape[0], actions.shape[1] // self.frames_per_step, self.action_dim)
        return (actions - self.action_mean) / self.action_std

    def denormalize_actions(self, a):
        """standardised [B, T, 3r] -> raw deltas [B, T * r, 3]."""
        a = a * self.action_std + self.action_mean
        return a.reshape(a.shape[0], a.shape[1] * self.frames_per_step, 3)

    def embed_ego(self, velocity, acceleration, driving_command):
        """velocity [B, 2], acceleration [B, 2], driving_command [B, 4] -> [B, 1, hidden_dim]."""
        v = (velocity - self.ego_mean[:2]) / self.ego_std[:2]
        a = (acceleration - self.ego_mean[2:]) / self.ego_std[2:]
        return self.ego_embedder(torch.cat([driving_command, v, a], dim=-1)).unsqueeze(1)

    def _drop_past_actions(self, tokens):
        """Training: replace ALL context action tokens of a random subset of samples by the learned null token."""
        if self.past_action_null is None or not self.training:
            return tokens
        B, nc = tokens.shape[0], self.num_context
        null = self.past_action_null.to(tokens.dtype).view(1, 1, -1).expand(B, nc, -1)
        drop = torch.rand(B, 1, 1, device=tokens.device) < self.past_action_dropout
        return torch.cat([torch.where(drop, null, tokens[:, :nc]), tokens[:, nc:]], dim=1)

    # ----------------------------------------------------------------------------------------- training
    def loss(self, frames, actions, velocity, acceleration, driving_command):
        """frames [B, 12, 3, H, W] and actions [B, 12, 3]: 4 context + 8 future frames.
        Returns a dict with the total `loss` and its terms."""
        nc = self.num_context
        z, feats = self.encode_frames(frames)                                 # [B, T, h, w, C]
        a = self.normalize_actions(actions)                                   # [B, T, 3r]
        ego = self.embed_ego(velocity, acceleration, driving_command)
        B, T = z.shape[:2]

        # one flow time per sample, shared by all future steps; context steps are clean (t = 1)
        t_fut = torch.sigmoid(torch.randn(B, device=z.device) * self.P_std + self.P_mean)
        t = torch.cat([torch.ones(B, nc, device=z.device), t_fut[:, None].expand(B, T - nc)], dim=1)   # [B, T]
        t_z, t_a = t.view(B, T, 1, 1, 1), t.view(B, T, 1)
        z_t = t_z * z + (1 - t_z) * torch.randn_like(z)
        a_t = t_a * a + (1 - t_a) * torch.randn_like(a)
        # stop-gradient on the noisy future: predictive gradients reach the tokenizer through the context only
        z_t = torch.cat([z_t[:, :nc], z_t[:, nc:].detach()], dim=1)
        a_t = torch.cat([a_t[:, :nc], a_t[:, nc:].detach()], dim=1)

        tokens = self._drop_past_actions(self.action_in(a_t))
        z_pred, a_tok = self.predictor(z_t, tokens, t_fut, ego)
        a_pred = self.action_out(a_tok)

        # velocity-space flow-matching losses on the future steps
        tz, ta = t_z[:, nc:], t_a[:, nc:]
        vel = lambda x, x_t, tt: (x - x_t) / (1 - tt).clamp_min(5e-2)
        video_loss = (vel(z_pred[:, nc:], z_t[:, nc:], tz) - vel(z[:, nc:], z_t[:, nc:], tz).detach()).pow(2).mean()
        action_loss = (vel(a_pred[:, nc:], a_t[:, nc:], ta) - vel(a[:, nc:], a_t[:, nc:], ta).detach()).pow(2).mean()

        # reconstruction of the VFM features from the encoded latents (all steps) and the predicted ones (future)
        def recon(latents, target):
            rec = self.tokenizer.decode(einops.rearrange(latents, 'b t h w c -> (b t) (h w) c'))
            return F.mse_loss(rec, target) + (1 - F.cosine_similarity(rec, target, dim=-1).mean())

        feats_fut = einops.rearrange(feats, '(b t) n d -> b t n d', b=B)[:, nc:].flatten(0, 1)
        recon_loss = recon(z, feats)
        recon_pred_loss = recon(z_pred[:, nc:], feats_fut)
        loss = action_loss + video_loss + recon_loss + recon_pred_loss
        return {"loss": loss, "action_loss": action_loss, "video_loss": video_loss,
                "recon_loss": recon_loss, "recon_pred_loss": recon_pred_loss}

    # ----------------------------------------------------------------------------------------- planning
    @torch.no_grad()
    def plan(self, context_frames, context_actions, velocity, acceleration, driving_command, steps=1):
        """context_frames [B, 4, 3, H, W], context_actions [B, 4, 3] -> future action deltas [B, 8, 3].

        Future latents and actions start from Gaussian noise (t = 0) and are integrated to t = 1 with `steps`
        Euler steps of the x-prediction flow. steps = 1 (the paper) is a single forward pass.
        """
        nc, N = self.num_context, self.num_future
        z_ctx, _ = self.encode_frames(context_frames)
        a_ctx = self.normalize_actions(context_actions)
        ego = self.embed_ego(velocity, acceleration, driving_command)
        B = z_ctx.shape[0]
        z = torch.cat([z_ctx, torch.randn(B, N, *z_ctx.shape[2:], device=z_ctx.device)], dim=1)
        a = torch.cat([a_ctx, torch.randn(B, N, a_ctx.shape[-1], device=a_ctx.device)], dim=1)
        ts = torch.linspace(0.0, 1.0, steps + 1, device=z.device)
        for t0, t1 in zip(ts[:-1], ts[1:]):
            z_pred, a_tok = self.predictor(z, self.action_in(a), torch.full((B,), t0.item(), device=z.device), ego)
            a_pred = self.action_out(a_tok)
            denom = (1 - t0).clamp_min(5e-2)
            v_z = (z_pred[:, nc:] - z[:, nc:]) / denom                       # velocities implied by the x-prediction
            v_a = (a_pred[:, nc:] - a[:, nc:]) / denom
            z = torch.cat([z[:, :nc], z[:, nc:] + (t1 - t0) * v_z], dim=1)
            a = torch.cat([a[:, :nc], a[:, nc:] + (t1 - t0) * v_a], dim=1)
        return self.denormalize_actions(a[:, nc:])
