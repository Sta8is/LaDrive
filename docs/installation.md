# Installation

One Python environment runs LaDrive and both NAVSIM devkits. The devkits are not pip-installed: the scripts put
`navsim_v1/` or `navsim_v2/` on `PYTHONPATH` (`use_navsim` in `scripts/env.sh`), because both are the package
`navsim` and only one may be importable at a time.

## Environment

Tested: Python 3.11, torch 2.12.1 / torchvision 0.27.1 (CUDA 13), GH200 (aarch64). Any recent torch should work.

```bash
git clone https://github.com/Sta8is/LaDrive.git && cd LaDrive
python3.11 -m venv .venv && source .venv/bin/activate      # or: uv venv --python 3.11 .venv
pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Notes
- `numpy==1.26.4`: with numpy 1.23 (NAVSIM's pin) the comfort terms of the score came out as zero on one of our
  machines (through `scipy.signal.savgol_filter`), which caps PDMS near 0.75.
- If your shell loads a site Python (e.g. Lmod modules), make sure its packages do not leak in through
  `PYTHONPATH`; the scripts overwrite `PYTHONPATH`, but an interactive shell may not.

## Paths

Edit the defaults at the top of `scripts/env.sh` (or export the variables before calling a script):

| variable | what |
|---|---|
| `OPENSCENE_DATA_ROOT` | NAVSIM data root (see [data_navsim.md](data_navsim.md)) |
| `NUPLAN_MAPS_ROOT` | nuPlan maps (default `$OPENSCENE_DATA_ROOT/maps`) |
| `NAVSIM_EXP_ROOT` | outputs: scores, training runs, metric caches |
| `METRIC_CACHE_NAVTEST_V1`, `METRIC_CACHE_NAVTEST_V2`, `METRIC_CACHE_NAVHARD` | metric caches (default under `$NAVSIM_EXP_ROOT`) |
| `TORCH_HOME` | torch.hub cache (DINOv2 code and weights) |
| `VJEPA_CKPT` | V-JEPA 2.1 ViT-L weights, only to train the V-JEPA model |

## Frozen encoders

- **DINOv2 ViT-B/14 (registers)** is fetched by `torch.hub` from `facebookresearch/dinov2` on first use.
  Machines without internet need a pre-filled `TORCH_HOME` (run any LaDrive script once on a machine with
  internet, or copy `$TORCH_HOME/hub`).
- **V-JEPA 2.1 ViT-L/16**: training needs Meta's `vjepa2_1_vitl_dist_vitG_384.pt` (released with
  [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2)); set `VJEPA_CKPT` to it. The model code
  is vendored in `ladrive/third_party/vjepa2`.

Released LaDrive checkpoints contain the frozen encoder weights, so evaluation needs neither download
(DINOv2 still needs the torch.hub code, without weights).
