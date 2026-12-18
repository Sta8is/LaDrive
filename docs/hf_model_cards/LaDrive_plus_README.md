---
language:
- en
license: apache-2.0
tags:
- World Models
- World-Action Models
- End-to-End Driving
- Autonomous Driving
pipeline_tag: robotics
library_name: pytorch
---

# LaDrive+ (V-JEPA 2.1-L): End-to-End Driving Can Be Simpler Than You Think with World-Action Models

![image](overview.png)

LaDrive is a world-action model for end-to-end driving. It keeps a general-purpose vision foundation model (VFM) frozen and learns a compact prediction space on top of it: a tokenizer compresses the VFM features, and a single world-action transformer jointly predicts future scene latents and ego actions with flow matching, planning the 4-second horizon in one forward pass. The tokenizer, shaped by scene forecasting and action supervision, is trained end to end with the predictor. The model uses one front camera and learns from driving demonstrations alone, without perception labels or planning-score supervision.

This repository contains **LaDrive+**, the closed-loop model: the same architecture as LaDrive with V-JEPA 2.1 ViT-L/16, trained on NAVSIM navtrain plus 25% of PhysicalAI-AV (60k steps). It is the model used for the closed-loop results (HUGSIM, Odyssey, AlpaSim).

## Paper
[LaDrive: End-to-End Driving Can Be Simpler Than You Think with World-Action Models](https://arxiv.org/abs/2612.25437)

## Code
The official implementation can be found on GitHub: [https://github.com/Sta8is/LaDrive](https://github.com/Sta8is/LaDrive)

## Checkpoint

| File | Description |
|---|---|
| `model.ckpt` | LaDrive+, frozen V-JEPA 2.1 ViT-L/16, navtrain + 25% PhysicalAI-AV (agent config `ladrive_vjepa`) |
| `vjepa21_vitl_l5-11-17-23_navtrain.pth` | per-channel mean/std of the frozen VFM features (the statistics stored inside `model.ckpt`), needed only to start a training run: `FEAT_STATS=<path> bash scripts/train_navsim.sh ladrive_vjepa` |
| `config.json` | model metadata (agent config, encoder, training data) |

The checkpoint contains the model weights, including the frozen VFM and the feature statistics, so evaluation needs neither the original VFM weights nor a separate statistics file. The statistics are also provided as a standalone file for training.

## Sample Usage
```bash
hf download Sta8is/LaDrive_plus --local-dir checkpoints/ladrive_plus
bash scripts/eval_navtest.sh v1 ladrive_vjepa checkpoints/ladrive_plus/model.ckpt    # PDMS
bash scripts/eval_navtest.sh v2 ladrive_vjepa checkpoints/ladrive_plus/model.ckpt    # EPDMS
```
See [docs/checkpoints.md](https://github.com/Sta8is/LaDrive/blob/main/docs/checkpoints.md) for the checkpoint format and the feature statistics needed to start a training run.

## Citation
```bibtex
@article{karypidis2026ladrive,
  title={LaDrive: End-to-End Driving Can Be Simpler Than You Think with World-Action Models},
  author={Karypidis, Efstathios and Zablocki, Eloi and Boulch, Alexandre and Bursuc, Andrei and Komodakis, Nikos and Cord, Matthieu and Gidaris, Spyros},
  journal={arXiv preprint arXiv:2612.25437},
  year={2026}
}
```
