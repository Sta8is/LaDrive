"""Frozen vision foundation models (VFMs) and their multi-layer features.

dinov2 : DINOv2 ViT-B/14 with registers (torch.hub), on 224x448 frames -> a 16x32 patch grid.
         Feature of one frame = intermediate layers 2/5/8/11 (each through the final LayerNorm), concatenated: 3072-d.
         One feature step per frame.
vjepa  : V-JEPA 2.1 ViT-L/16 video encoder, on 256x512 frames -> a 16x32 patch grid.
         It embeds two consecutive frames (a "tubelet") into one feature step, so features are at 1 Hz.
         Feature = layers 5/11/17/23, each through its own LayerNorm, concatenated: 4096-d.
"""
import torch
import torch.nn as nn

VFMS = {
    #          image size, frames per feature step, feature width
    "dinov2": dict(img_size=(224, 448), frames_per_step=1, feat_dim=4 * 768),
    "vjepa": dict(img_size=(256, 512), frames_per_step=2, feat_dim=4 * 1024),
}


def _build_vjepa(img_size, ckpt_path=None):
    from .third_party.vjepa2.vision_transformer import vit_large

    model = vit_large(
        img_size=tuple(img_size), patch_size=16, num_frames=12, tubelet_size=2, use_rope=True, use_sdpa=True,
        use_silu=False, wide_silu=True, use_activation_checkpointing=False, interpolate_rope=True,
        modality_embedding=True, img_temporal_dim_size=1, pretrained_img_size=(256, 256),
    )
    if ckpt_path:   # Meta's V-JEPA 2.1 release file: the EMA encoder, with keys prefixed by "module.backbone."
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = {k.split("module.backbone.", 1)[-1]: v for k, v in payload["ema_encoder"].items()}
        model.load_state_dict(sd, strict=True)
    assert model.out_layers_distillation == [5, 11, 17, 23], model.out_layers_distillation
    return model


class FrozenVFM(nn.Module):
    """A frozen VFM that maps frames to per-patch multi-layer features.

    pretrained=False builds the architecture only; its weights must then come from a LaDrive checkpoint
    (released checkpoints contain them).
    """

    def __init__(self, name="dinov2", vjepa_ckpt=None, pretrained=True):
        super().__init__()
        assert name in VFMS, f"unknown VFM {name!r}, expected one of {list(VFMS)}"
        self.name = name
        self.img_size = VFMS[name]["img_size"]
        self.frames_per_step = VFMS[name]["frames_per_step"]
        self.feat_dim = VFMS[name]["feat_dim"]
        if name == "dinov2":
            self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg", pretrained=pretrained)
            self.patch_size = 14
        else:
            if pretrained and not vjepa_ckpt:
                raise ValueError("backbone=vjepa needs vjepa_ckpt (vjepa2_1_vitl_dist_vitG_384.pt) unless the weights "
                                 "come from a LaDrive checkpoint (pretrained=False)")
            self.model = _build_vjepa(self.img_size, vjepa_ckpt if pretrained else None)
            self.patch_size = 16
        self.grid = (self.img_size[0] // self.patch_size, self.img_size[1] // self.patch_size)
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.model.eval()   # always frozen, also inside a model put in training mode
        return self

    @torch.no_grad()
    def forward(self, frames):
        """frames [B, F, 3, H, W] (ImageNet-normalised) -> features [B * F / frames_per_step, H/p * W/p, feat_dim]."""
        B, F = frames.shape[:2]
        if self.name == "vjepa":
            clips = frames.reshape(B * F // 2, 2, *frames.shape[2:])                 # [K, 2, 3, H, W]
            return self.model(clips.permute(0, 2, 1, 3, 4), training=True)         # [K, N, 4096]
        feats = self.model.get_intermediate_layers(frames.flatten(0, 1), n=[2, 5, 8, 11], reshape=False)
        return torch.cat(feats, dim=-1)                                             # [B*F, N, 3072]
