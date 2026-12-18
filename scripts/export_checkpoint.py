"""Write a release checkpoint: {"state_dict": LaDriveModel weights, "config": agent config name}.

Accepts a Lightning checkpoint from `ladrive.train` or from the original research code (converted on the fly),
or an already exported checkpoint. Optimizer state and Lightning bookkeeping are dropped.

    python scripts/export_checkpoint.py SRC.ckpt DST.ckpt --agent ladrive_vjepa [--drop-vfm]

--drop-vfm leaves out the frozen VFM weights (smaller file); the VFM is then loaded from its original release
when the checkpoint is used, which for V-JEPA 2.1 needs VJEPA_CKPT.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ladrive.checkpoint import read_state_dict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--agent", required=True, help="config in configs/agent/ the checkpoint belongs to")
    ap.add_argument("--drop-vfm", action="store_true")
    a = ap.parse_args()
    sd = read_state_dict(a.src)
    if a.drop_vfm:
        sd = {k: v for k, v in sd.items() if not k.startswith("vfm.")}
    os.makedirs(os.path.dirname(os.path.abspath(a.dst)), exist_ok=True)
    torch.save({"state_dict": sd, "config": a.agent}, a.dst)
    n = sum(v.numel() for k, v in sd.items() if not k.startswith("vfm."))
    print(f"{a.dst}: {len(sd)} tensors, {n / 1e6:.1f}M values outside the frozen VFM, {os.path.getsize(a.dst) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
