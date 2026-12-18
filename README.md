<div align="center">
<h1>LaDrive: End-to-End Driving Can Be Simpler Than You Think with World-Action Models</h1>

[Efstathios Karypidis](https://scholar.google.com/citations?user=jif2JYsAAAAJ&hl=en)<sup>1,2,3,*</sup>, [Éloi Zablocki](https://scholar.google.com/citations?user=dOkbUmEAAAAJ&hl=en)<sup>2</sup>, [Alexandre Boulch](https://scholar.google.com/citations?user=iJ3qFGAAAAAJ&hl=en)<sup>2</sup>, [Andrei Bursuc](https://scholar.google.com/citations?user=HTfERCsAAAAJ&hl=en)<sup>2</sup>,  
[Nikos Komodakis](https://scholar.google.com/citations?user=xCPoT4EAAAAJ&hl=en)<sup>1,4,5</sup>, [Matthieu Cord](https://scholar.google.com/citations?user=SpAotDcAAAAJ&hl=en)<sup>2,6</sup>, [Spyros Gidaris](https://scholar.google.com/citations?user=7atfg7EAAAAJ&hl=en)<sup>2</sup>

<sup>1</sup>Archimedes, Athena Research Center, Greece  <sup>2</sup>valeo.ai  
<sup>3</sup>National Technical University of Athens  <sup>4</sup>University of Crete  <sup>5</sup>IACM-Forth  <sup>6</sup>Sorbonne Université, CNRS, ISIR, Paris, France

<sub>\*Work was done during an internship at valeo.ai. Corresponding author: e.karypidis@athenarc.gr.</sub>

<a href="https://ladrive-wam.github.io/ladrive"><img src="https://img.shields.io/badge/-Project_Page-green.svg?colorA=333&logo=html5" alt="Project Page"></a>
<a href="https://arxiv.org/abs/2612.25437"><img src="https://img.shields.io/badge/arXiv-2612.25437-b31b1b.svg" alt="arXiv"></a>
<a href="https://huggingface.co/collections/Sta8is/ladrive"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Models-yellow.svg" alt="Hugging Face models"></a>

</div>

<img src="assets/overview.png" width="100%"/>

<sub>**LaDrive keeps the VFM frozen and learns the prediction space.** A frozen VFM (DINOv2 or V-JEPA 2.1) extracts
features from the front-camera frames and the tokenizer encoder compresses them into compact latents. A single joint
world-action DiT, conditioned on the ego status, denoises the future latents and ego actions together by flow matching.
The tokenizer is trained jointly with the DiT, and the gradients of all losses (dashed arrows) reach it. Dashed boxes
are used only for training. At test time, the future starts from pure noise and one forward pass gives the trajectory.</sub>

<br>

This repository contains the official implementation of the paper **LaDrive: End-to-End Driving Can Be Simpler Than
You Think with World-Action Models**.

LaDrive is a world-action model for driving. From a single front camera, it predicts the future scene and the
ego trajectory together, in a compact latent space learned on top of a frozen vision foundation model (VFM).

- **Frozen VFM**: DINOv2 ViT-B/14 (one feature step per frame) or V-JEPA 2.1 ViT-L/16 (one step per two frames).
  Features of four intermediate layers are concatenated.
- **Tokenizer**: a small transformer autoencoder compresses the VFM features to 256 channels per patch. It is
  trained jointly with the predictor, so forecasting and planning both shape the latent space; a reconstruction
  loss keeps the VFM information.
- **World-action predictor**: one spatiotemporal diffusion transformer (12 blocks, width 1152) that generates the
  future latents and the future ego actions together with flow matching. Planning is a single forward pass.

No perception labels, no planning-score supervision, no route input: LaDrive learns from driving demonstrations.

## Results

LaDrive uses a single front camera and no annotations. Mean ± sample std over 3 training seeds (LaDrive+ is a single
training run). Full tables, with prior methods and sub-metrics, are in [results/](results/README.md).

| | NAVSIM v1 navtest, PDMS | NAVSIM v2 navtest, EPDMS | NAVSIM v2 navhard, EPDMS |
|---|---|---|---|
| LaDrive (DINOv2-B) | 91.1 ± 0.1 | 91.3 ± 0.1 | 37.4 ± 0.3 |
| LaDrive (V-JEPA 2.1-L) | 91.1 ± 0.1 | 91.3 ± 0.1 | 37.0 ± 1.5 |
| LaDrive+ (V-JEPA 2.1-L, NAVSIM + PhysicalAI-AV) | 91.3 | 91.4 | 36.0 ± 0.2 |

Zero-shot or in-domain closed-loop evaluation, with a single camera:

| | HUGSIM HD-Score | Odyssey RouteDS (non-reactive / reactive) | AlpaSim nuPlan, scene score | AlpaSim Physical AI, scene score |
|---|---|---|---|---|
| WA-JEPA (4 cameras, reproduced) | 44.7 | 30.9 / 35.6 | 89.7 | 34.4 |
| LaDrive (DINOv2-B) | 48.5 ± 0.9 | 36.2 ± 2.7 / 40.0 ± 1.8 | 92.7 ± 0.3 | 47.8 ± 1.8 |
| LaDrive (V-JEPA 2.1-L) | 48.6 ± 1.2 | 38.9 ± 1.4 / 40.7 ± 2.8 | 94.4 ± 0.2 | 52.4 ± 1.0 |
| LaDrive+ (V-JEPA 2.1-L) | 54.3 | 39.8 / 42.1 | 94.5 | 61.8 |

The NAVSIM and HUGSIM evaluations are in this repository ([docs/eval_hugsim.md](docs/eval_hugsim.md)); Odyssey and AlpaSim will be added.

<p align="center">
  <img src="assets/demo/navsim.gif" width="49%"/> <img src="assets/demo/hugsim.gif" width="49%"/><br>
  <img src="assets/demo/odyssey.gif" width="49%"/> <img src="assets/demo/alpasim.gif" width="49%"/><br>
  <sub>Left to right, top to bottom: NAVSIM (plan in red, human in green), HUGSIM, Odyssey and AlpaSim rollouts of LaDrive.
  More clips on the project page.</sub>
</p>

## Repository layout

```
ladrive/              the model and its NAVSIM agent
  encoders.py         frozen VFMs (DINOv2, V-JEPA 2.1) and their multi-layer features
  tokenizer.py        feature tokenizer (encoder + decoder)
  predictor.py        world-action predictor (spatiotemporal DiT)
  model.py            LaDriveModel: training loss (flow matching + reconstruction) and planning
  agent.py            NAVSIM agent (works with both NAVSIM v1 and v2)
  features.py         NAVSIM feature / target builders
  checkpoint.py       checkpoint loading (released, training and legacy formats)
  train.py            training entry point
  third_party/vjepa2  V-JEPA 2.1 ViT code (MIT, from facebookresearch/vjepa2)
configs/agent/        ladrive_dinov2.yaml, ladrive_vjepa.yaml (every model and training argument)
assets/               overview figure and demo clips
navsim_v1/            NAVSIM devkit v1.1, unmodified (PDMS scorer)
navsim_v2/            NAVSIM devkit v2.2, unmodified (EPDMS scorer, navhard, training)
hugsim/               HUGSIM agent (adapter + launcher) and the HD-Score aggregation
scripts/              env.sh, metric caching, evaluation, training, checkpoint export
docs/                 installation, data, NAVSIM and HUGSIM evaluation, training, checkpoints
results/              result tables of the paper (NAVSIM and closed loop)
```

Both devkits are the Python package `navsim`; the scripts put exactly one of them on `PYTHONPATH`
(`use_navsim v1|v2` in `scripts/env.sh`). One Python environment serves both.

## Quick start

```bash
# 1. environment and data: docs/installation.md, docs/data_navsim.md; then edit the paths in scripts/env.sh
# 2. metric caches (once)
bash scripts/cache_metrics.sh v1 navtest
bash scripts/cache_metrics.sh v2 navtest
# 3. evaluate a released checkpoint (download: https://huggingface.co/collections/Sta8is/ladrive)
hf download Sta8is/LaDrive_vjepa2.1 --local-dir checkpoints/ladrive_vjepa
bash scripts/eval_navtest.sh v1 ladrive_vjepa checkpoints/ladrive_vjepa/model.ckpt    # PDMS
bash scripts/eval_navtest.sh v2 ladrive_vjepa checkpoints/ladrive_vjepa/model.ckpt    # EPDMS
bash scripts/eval_navhard.sh    ladrive_vjepa checkpoints/ladrive_vjepa/model.ckpt    # navhard (run 3 times)
# 4. train (FEAT_STATS: the feature-statistics file in the Hugging Face repository of the encoder)
FEAT_STATS=checkpoints/ladrive_dinov2/dinov2_vitb14reg_l2-5-8-11.pth bash scripts/train_navsim.sh ladrive_dinov2
```

Details: [installation](docs/installation.md), [NAVSIM data](docs/data_navsim.md),
[NAVSIM evaluation](docs/eval_navsim.md), [HUGSIM evaluation](docs/eval_hugsim.md), [training](docs/train_navsim.md), [checkpoints](docs/checkpoints.md).

## Citation

```bibtex
@article{karypidis2026ladrive,
  title={LaDrive: End-to-End Driving Can Be Simpler Than You Think with World-Action Models},
  author={Karypidis, Efstathios and Zablocki, Eloi and Boulch, Alexandre and Bursuc, Andrei and Komodakis, Nikos and Cord, Matthieu and Gidaris, Spyros},
  journal={arXiv preprint arXiv:2612.25437},
  year={2026}
}
```

## License

The LaDrive code is released under the Apache License 2.0 (see [LICENSE](LICENSE)). The bundled NAVSIM devkits and the
vendored V-JEPA 2 code keep their own licenses (in their folders).

## Acknowledgements

NAVSIM ([autonomousvision/navsim](https://github.com/autonomousvision/navsim)) is included unmodified in
`navsim_v1/` (v1.1) and `navsim_v2/` (v2.2), under its Apache 2.0 license. The V-JEPA 2.1 encoder code is from
[facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) (MIT). DINOv2 is loaded from
[facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) through `torch.hub`. The closed-loop evaluations are based on two public valeo.ai repositories: [valeoai/HUGSIM_garage](https://github.com/valeoai/HUGSIM_garage),
a fork of [HUGSIM](https://github.com/hyzhou404/HUGSIM), for HUGSIM, and
[valeoai/Alpasim_garage](https://github.com/valeoai/Alpasim_garage) for AlpaSim.
