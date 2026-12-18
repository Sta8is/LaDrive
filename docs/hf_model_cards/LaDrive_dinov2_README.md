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

# LaDrive (DINOv2-B): End-to-End Driving Can Be Simpler Than You Think with World-Action Models

![image](overview.png)

LaDrive is a world-action model for end-to-end driving. It keeps a general-purpose vision foundation model (VFM) frozen and learns a compact prediction space on top of it: a tokenizer compresses the VFM features, and a single world-action transformer jointly predicts future scene latents and ego actions with flow matching, planning the 4-second horizon in one forward pass. The tokenizer, shaped by scene forecasting and action supervision, is trained end to end with the predictor. The model uses one front camera and learns from driving demonstrations alone, without perception labels or planning-score supervision.

This repository contains **LaDrive with a frozen DINOv2 ViT-B/14 encoder**, trained on NAVSIM navtrain.

## Paper
[LaDrive: End-to-End Driving Can Be Simpler Than You Think with World-Action Models](https://arxiv.org/abs/2612.25437)

## Code
The official implementation can be found on GitHub: [https://github.com/Sta8is/LaDrive](https://github.com/Sta8is/LaDrive)

## Checkpoint

| File | Description |
|---|---|
| `model.ckpt` | LaDrive, frozen DINOv2 ViT-B/14, navtrain (agent config `ladrive_dinov2`) |
| `dinov2_vitb14reg_l2-5-8-11.pth` | per-channel mean/std of the frozen VFM features (the statistics stored inside `model.ckpt`), needed only to start a training run: `FEAT_STATS=<path> bash scripts/train_navsim.sh ladrive_dinov2` |
| `config.json` | model metadata (agent config, encoder, training data) |

The checkpoint contains the model weights, including the frozen VFM and the feature statistics, so evaluation needs neither the original VFM weights nor a separate statistics file. The statistics are also provided as a standalone file for training.

## Sample Usage
```bash
hf download Sta8is/LaDrive_dinov2 --local-dir checkpoints/ladrive_dinov2
bash scripts/eval_navtest.sh v1 ladrive_dinov2 checkpoints/ladrive_dinov2/model.ckpt    # PDMS
bash scripts/eval_navtest.sh v2 ladrive_dinov2 checkpoints/ladrive_dinov2/model.ckpt    # EPDMS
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
