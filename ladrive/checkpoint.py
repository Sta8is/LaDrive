"""Loading LaDrive weights.

Three formats are accepted:
  * a released checkpoint: {"state_dict": <LaDriveModel state dict>, "config": {...}},
  * a Lightning checkpoint written by `ladrive.train` (keys prefixed by "agent.model."),
  * a Lightning checkpoint of the original research code (keys prefixed by "agent._model."), converted on the fly
    by `convert_legacy_state_dict` (module names changed when the code was cleaned up).
"""
import re

import torch

from .model import EGO_ACC_MEAN, EGO_ACC_STD, EGO_VEL_MEAN, EGO_VEL_STD

_LEGACY_PREFIX = "agent._model."
_TRAIN_PREFIX = "agent.model."

# legacy predictor sub-module names -> new names (inside "wam.transformer.layers.<i>.")
_BLOCK_PARTS = {"0.norm.": "norm_t.", "0.fn.": "attn_t.", "1.norm.": "norm_s.", "1.fn.": "attn_s.",
                "2.norm.": "norm_ff.", "2.fn.": "ff."}
_RENAMES = [   # (legacy prefix, new prefix), first match wins
    ("dino_v2.", "vfm.model."),
    ("mean_f", "feat_mean"), ("std_f", "feat_std"),
    ("action_proj_in.", "action_in."), ("action_proj_out.", "action_out."),
    ("ego_embedder.", "ego_embedder."), ("past_action_null", "past_action_null"),
    ("ae.norm.", "tokenizer.norm."),
    ("wam.t_embedder.", "predictor.t_embedder."), ("wam.fc_in.", "predictor.fc_in."),
    ("wam.transformer.adaLN_mods.", "predictor.adaLN."),
    ("wam.fc_out.norm_final.", "predictor.fc_out.norm."), ("wam.fc_out.linear.", "predictor.fc_out.linear."),
    ("wam.fc_out.adaLN_modulation.", "predictor.fc_out.adaLN."),
    ("wam.act_norm_final.", "predictor.act_norm."), ("wam.act_adaLN.", "predictor.act_adaLN."),
]
# legacy buffers that are now constants (their values are checked against the constants)
_CONSTANTS = {"ego_vel_mean": EGO_VEL_MEAN, "ego_vel_std": EGO_VEL_STD, "ego_acc_mean": EGO_ACC_MEAN, "ego_acc_std": EGO_ACC_STD}


def convert_legacy_state_dict(sd):
    """State dict of the research code's LatentWAMModel (without the "agent._model." prefix) -> LaDriveModel."""
    out = {}
    # the tokenizer was an nn.ModuleList: [in-proj, blocks..., norm, out-proj] for both encoder and decoder
    n_blocks = max(int(m.group(1)) for k in sd for m in [re.match(r"ae\.encoder\.(\d+)\.attn\.", k)] if m)   # blocks are 1..L
    tok = {0: "{}_in.", n_blocks + 1: "{}_norm.", n_blocks + 2: "{}_out."}
    for k, v in sd.items():
        if k.startswith(("wam.pos_embd_spat.", "wam.pos_embd_temp.")):
            continue                                                     # RoPE tables, now computed on the fly
        if k in _CONSTANTS:
            assert torch.allclose(v.float().cpu(), torch.tensor(_CONSTANTS[k])), f"{k}={v} differs from the constant"
            continue
        m = re.match(r"ae\.(encoder|decoder)\.(\d+)\.(.*)", k)
        if m:
            part, i, rest = m.group(1)[:3], int(m.group(2)), m.group(3)
            new = tok[i].format(part) if i in tok else f"{part}_blocks.{i - 1}."
            out["tokenizer." + new + rest] = v
            continue
        m = re.match(r"wam\.transformer\.layers\.(\d+)\.(\d\.(?:norm|fn)\.)(.*)", k)
        if m:
            out[f"predictor.blocks.{m.group(1)}.{_BLOCK_PARTS[m.group(2)]}{m.group(3)}"] = v
            continue
        for old, new in _RENAMES:
            if k.startswith(old):
                out[new + k[len(old):]] = v
                break
        else:
            raise KeyError(f"unexpected key in legacy checkpoint: {k}")
    return out


def read_state_dict(path):
    """Returns the LaDriveModel state dict stored in any of the accepted checkpoint formats."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    if any(k.startswith(_LEGACY_PREFIX) for k in sd):
        return convert_legacy_state_dict({k[len(_LEGACY_PREFIX):]: v for k, v in sd.items() if k.startswith(_LEGACY_PREFIX)})
    if any(k.startswith(_TRAIN_PREFIX) for k in sd):
        return {k[len(_TRAIN_PREFIX):]: v for k, v in sd.items() if k.startswith(_TRAIN_PREFIX)}
    return sd


def has_vfm_weights(path):
    """True if the checkpoint contains the frozen VFM weights (released checkpoints do, unless exported with --drop-vfm)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    keys = ckpt.get("state_dict", ckpt).keys()
    return any(k.startswith(("vfm.", _TRAIN_PREFIX + "vfm.", _LEGACY_PREFIX + "dino_v2.")) for k in keys)


def load_weights(model, path, vfm_pretrained):
    """Loads a checkpoint into a LaDriveModel. The frozen VFM weights may be absent from the checkpoint only if
    the model already loaded them from their original release (vfm_pretrained=True)."""
    sd = read_state_dict(path)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not (vfm_pretrained and k.startswith("vfm."))]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint {path} does not match the model: missing {missing[:8]}, unexpected {unexpected[:8]}")


def build_model(path, agent=None):
    """LaDriveModel for inference, built from a checkpoint alone (closed-loop adapters, notebooks).

    The architecture comes from configs/agent/<name>.yaml; <name> is the checkpoint's "config" entry (released
    checkpoints have one) or `agent`. The VFM weights come from the checkpoint when it contains them.
    """
    import os

    from omegaconf import OmegaConf

    from .model import LaDriveModel

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.environ.setdefault("LADRIVE_ROOT", root)
    ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    name = agent or ckpt.get("config")
    if name is None:
        raise ValueError(f"{path} does not name its agent config; pass agent='ladrive_dinov2' or 'ladrive_vjepa'")
    cfg = OmegaConf.to_container(OmegaConf.load(os.path.join(root, "configs", "agent", f"{name}.yaml")).model, resolve=True)
    vfm = not has_vfm_weights(path)
    cfg.update(load_vfm_weights=vfm, feat_stats_path=None)
    model = LaDriveModel(**cfg)
    load_weights(model, path, vfm_pretrained=vfm)
    return model.eval()
