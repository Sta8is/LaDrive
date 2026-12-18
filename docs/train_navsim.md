# Training on NAVSIM (navtrain)

```bash
FEAT_STATS=/path/to/dinov2_vitb14reg_l2-5-8-11.pth \
bash scripts/train_navsim.sh ladrive_dinov2                       # DINOv2-B
FEAT_STATS=/path/to/vjepa21_vitl_l5-11-17-23_navtrain.pth VJEPA_CKPT=/path/to/vjepa2_1_vitl_dist_vitG_384.pt \
bash scripts/train_navsim.sh ladrive_vjepa                        # V-JEPA 2.1-L
```

`FEAT_STATS` is the feature-statistics file of the encoder (it is in the Hugging Face repository of the encoder, see [checkpoints.md](checkpoints.md)).

The script runs `python -m ladrive.train` (NAVSIM v2 devkit, its `default_training` config) with:

| setting | value |
|---|---|
| data | navtrain, front camera, 4 context + 8 future frames per sample |
| schedule | 20 epochs, effective batch 64 (26,600 optimizer steps) |
| optimizer | AdamW (betas 0.9 / 0.95), lr 6.4e-4, weight decay 0.2, gradient clipping 1.0 |
| lr schedule | linear warm-up over the first 10% of the steps (from lr/3), then cosine decay to 0 |
| precision | bf16 mixed; BatchNorm statistics synchronised across GPUs |

The effective batch is fixed at 64: the script derives gradient accumulation from the number of GPUs and the
per-GPU batch (`NUM_NODES`, `GPUS_PER_NODE`, `BATCH_SIZE`), so the experiment does not depend on the hardware.
The paper models used 4 nodes x 4 GPUs x batch 4 (about 5 h for DINOv2-B and 4 h for V-JEPA 2.1-L on GH200).

Output: `$NAVSIM_EXP_ROOT/<NAME>/<timestamp>/lightning_logs/version_0/checkpoints/` with `last.ckpt` and the
checkpoint with the lowest validation loss. Both can be evaluated directly (`scripts/eval_navtest.sh`), or
exported to the compact release format with `scripts/export_checkpoint.py`. Resume an interrupted run with
`bash scripts/train_navsim.sh <agent> +resume_ckpt=<path to last.ckpt>`.

## Several nodes (Slurm)

PyTorch Lightning expects one process per GPU, started by `srun`:

```bash
#SBATCH --nodes=4 --ntasks-per-node=4 --gres=gpu:4
srun bash scripts/train_navsim.sh ladrive_dinov2
```

If your cluster binds one GPU per task (`CUDA_VISIBLE_DEVICES` holds a single id), Lightning then sees one GPU
while being told 4; unset it for the training process: `srun env -u CUDA_VISIBLE_DEVICES bash scripts/train_navsim.sh ...`.

## Seeds

`seed=<n>` (Hydra override) sets the training seed (default 0).

## What is trained

The VFM stays frozen. The tokenizer, the predictor, the action and ego-status MLPs and the past-action null
token are trained jointly (about 0.4B parameters) with

    loss = action flow loss + scene flow loss + reconstruction (encoded latents) + reconstruction (predicted latents)

(see `ladrive/model.py`, `LaDriveModel.loss`). With probability 0.5 per sample, all past action tokens are replaced
by a learned null token, so the planner cannot rely on extrapolating the past motion.
