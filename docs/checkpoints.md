# Checkpoints

| name | encoder | training data | agent config | navtest PDMS / EPDMS |
|---|---|---|---|---|
| `ladrive_dinov2` | DINOv2 ViT-B/14 | navtrain | `ladrive_dinov2` | 91.27 / 91.45 |
| `ladrive_vjepa` | V-JEPA 2.1 ViT-L/16 | navtrain | `ladrive_vjepa` | 91.00 / 91.16 |
| `ladrive_plus` (LaDrive+) | V-JEPA 2.1 ViT-L/16 | navtrain + 25% of PhysicalAI-AV, 60k steps | `ladrive_vjepa` | 91.33 / 91.44 |

Download from the [Hugging Face collection](https://huggingface.co/collections/Sta8is/ladrive) and place each file as
`checkpoints/<name>/model.ckpt`:

| name | Hugging Face repository |
|---|---|
| `ladrive_dinov2` | [Sta8is/LaDrive_dinov2](https://huggingface.co/Sta8is/LaDrive_dinov2) |
| `ladrive_vjepa` | [Sta8is/LaDrive_vjepa2.1](https://huggingface.co/Sta8is/LaDrive_vjepa2.1) |
| `ladrive_plus` | [Sta8is/LaDrive_plus](https://huggingface.co/Sta8is/LaDrive_plus) |

LaDrive+ has the same architecture as `ladrive_vjepa` and uses the same agent config; only its training data
differs (its training code will be added together with the PhysicalAI-AV pipeline).

## Format

A released checkpoint is a `torch.save` dict:

```python
{"state_dict": <LaDriveModel.state_dict()>,   # including the frozen VFM weights and the feature statistics
 "config": "ladrive_vjepa"}                    # the agent config it belongs to
```

Because the frozen VFM weights and the feature mean/std are inside, evaluation needs neither the original VFM
weights nor the feature statistics file below.

`ladrive/checkpoint.py` also loads Lightning checkpoints written by `ladrive.train` (keys `agent.model.*`) and
checkpoints of the original research code (keys `agent._model.*`, converted on the fly).
`scripts/export_checkpoint.py` turns either into the release format (`--drop-vfm` leaves the frozen VFM out).

## Feature statistics

Per-channel mean and std of the concatenated VFM features, used to standardise them before the tokenizer. They are
only needed to **start a training run** (afterwards they live in the checkpoint), so they are not part of this
repository. Each Hugging Face model repository contains the file of its encoder next to `model.ckpt`; set `FEAT_STATS`
to it (read by `agent.model.feat_stats_path`, required by `scripts/train_navsim.sh`).

| file | in the repositories | encoder | computed on |
|---|---|---|---|
| `dinov2_vitb14reg_l2-5-8-11.pth` | `LaDrive_dinov2` | DINOv2 ViT-B/14-reg, layers 2/5/8/11 (3072-d) | frames at 224x448 |
| `vjepa21_vitl_l5-11-17-23_navtrain.pth` | `LaDrive_vjepa2.1`, `LaDrive_plus` (same file) | V-JEPA 2.1 ViT-L/16, layers 5/11/17/23 (4096-d) | navtrain, 256x512, 2-frame tubelets |

The files are `{"mean": [D], "std": [D]}` and equal the `feat_mean` / `feat_std` buffers inside the released checkpoints.
