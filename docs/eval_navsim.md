# Evaluation on NAVSIM

Three benchmarks, all on a single front camera:

| benchmark | metric | devkit | script |
|---|---|---|---|
| navtest | PDMS (NAVSIM v1) | `navsim_v1/` (v1.1 scorer) | `scripts/eval_navtest.sh v1 ...` |
| navtest | EPDMS (NAVSIM v2) | `navsim_v2/` (v2.2 scorer) | `scripts/eval_navtest.sh v2 ...` |
| navhard | two-stage EPDMS (NAVSIM v2) | `navsim_v2/` | `scripts/eval_navhard.sh ...` |

PDMS is computed with the original v1 devkit and scorer, not with a v1 mode of the v2 scorer. Build the metric
caches first ([data_navsim.md](data_navsim.md)).

## Commands

```bash
CKPT=checkpoints/ladrive_vjepa/model.ckpt
bash scripts/eval_navtest.sh v1 ladrive_vjepa $CKPT
bash scripts/eval_navtest.sh v2 ladrive_vjepa $CKPT
for i in 1 2 3; do bash scripts/eval_navhard.sh ladrive_vjepa $CKPT; done
python scripts/summarize_scores.py $NAVSIM_EXP_ROOT/ladrive_vjepa_navtest_v1 $NAVSIM_EXP_ROOT/ladrive_vjepa_navtest_v2 \
                                   $NAVSIM_EXP_ROOT/ladrive_vjepa_navhard
```

- The second argument is the agent config (`configs/agent/ladrive_dinov2.yaml` or `ladrive_vjepa.yaml`); it must
  match the checkpoint's encoder (the config name is stored in released checkpoints, key `config`).
- The run name is `NAME` (default: the folder that holds the checkpoint). Results go to
  `$NAVSIM_EXP_ROOT/<NAME>_navtest_<v1|v2>/<timestamp>/` and `$NAVSIM_EXP_ROOT/<NAME>_navhard/<timestamp>/`:
  one CSV row per scene with every sub-metric, the last row is the average.
- Extra arguments are Hydra overrides, e.g. `agent.infer_steps=2` (flow steps; the paper uses 1) or
  `train_test_split.scene_filter.max_scenes=50` (quick check on a few scenes).
- `NUM_WORKERS` (default 8) is the number of Ray workers. Each worker holds its own copy of the model on the
  GPU (about 3-5 GB for V-JEPA), so lower it on a small or shared GPU.

## Stochasticity

Planning starts from Gaussian noise, which is not seeded, so two evaluations of the same checkpoint differ
slightly: about ±0.1 on navtest. navhard is small and closed-loop-like (its second stage starts from the first
stage's outcome), so a run varies more; the paper reports the mean ± sample std over 3 evaluation runs.

## Expected numbers (released checkpoints)

| checkpoint | navtest PDMS (v1) | navtest EPDMS (v2) | navhard EPDMS, 3 runs |
|---|---|---|---|
| `ladrive_dinov2` (DINOv2-B) | 91.27 | 91.45 | 37.47 ± 0.36 |
| `ladrive_vjepa` (V-JEPA 2.1-L) | 91.00 | 91.16 | 35.40 ± 0.57 |
| `ladrive_plus` (V-JEPA 2.1-L, NAVSIM + PhysicalAI-AV) | 91.33 | 91.44 | 35.97 ± 0.17 |

These are the scores measured when the models were trained; a re-evaluation lands within the noise above.

## Run time

With 6 workers on one GH200, a navtest evaluation of the V-JEPA model took 20 minutes (v1) and 25 minutes (v2),
with both running at the same time on the same GPU.

A navhard evaluation (two stages, 6 workers, one GH200) took 23-24 minutes per run, so the 3 runs take about 1 h 10 min.
Our 3 runs of the V-JEPA model with this repository scored 35.98, 35.58 and 35.92 (35.83 ± 0.22), against 35.40 ± 0.57
measured with the original research code.

## Reproduction check of this code

`ladrive_vjepa` (V-JEPA 2.1-L) evaluated with this repository: 90.99 PDMS (v1) and 91.18 EPDMS (v2),
against 91.00 and 91.16 measured with the original research code. The difference is the sampling noise above;
with the same noise, both code bases give bit-identical trajectories (bf16 inference).
