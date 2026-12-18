# Evaluation on HUGSIM

[HUGSIM](https://github.com/hyzhou404/HUGSIM) is a closed-loop simulator: 3D Gaussian reconstructions of real
scenes (nuScenes, KITTI-360, Waymo, PandaSet) rendered from the ego's point of view, with scripted traffic. The
benchmark is the 436 scenarios of `official436` in four difficulty levels (80 easy, 157 medium, 96 hard, 103 extreme).
LaDrive is trained on NAVSIM only, so HUGSIM is a zero-shot test.

| | |
|---|---|
| simulator | [valeoai/HUGSIM_garage](https://github.com/valeoai/HUGSIM_garage), commit **`ddd0ef6`** (the paper numbers) |
| scenarios | `official436` (built by the garage's `prepare_benchmark.py`) |
| flag | `--as_drivor_paper` (simulator behaviour of the DrivoR paper's HUGSIM numbers; see below); optional `--outputs scoring` (smaller outputs) |
| step | 0.25 s (the shipped `configs/sim/kinematic.yaml`, unchanged) |
| agent | `hugsim/ladrive_agent.py` (this repository) |
| score | HD-Score = PDMS x route completion, aggregated by `hugsim/aggregate.py` |

## How it fits together

The simulator and the policy use different environments (different torch and CUDA versions) and talk through two
pipes. HUGSIM starts `hugsim/ladrive_agent.sh <cuda_id> <episode_dir>`; this launcher runs `ladrive_agent.py` with the
Python of the **LaDrive** environment. At every simulator step the simulator writes the observation to
`<episode_dir>/obs_pipe` and reads the plan from `<episode_dir>/plan_pipe`.

```
HUGSIM_garage env (simulator, renderer, scoring)  <-- obs_pipe / plan_pipe -->  LaDrive env (ladrive_agent.py)
```

What the agent does (details in the header of `hugsim/ladrive_agent.py`):

- **Input**: the front camera only (`CAM_FRONT`, 800x450), resized to the model's input size with the same
  preprocessing as NAVSIM; 4 context frames 0.5 s apart (simulator steps t, t-2, t-4, t-6); past ego-motion deltas
  computed from the simulator's poses; velocity and acceleration; the driving command of the scenario
  (HUGSIM right / left / forward mapped to NAVSIM's left / straight / right / unknown one-hot).
- **Output**: 8 waypoints at 0.5 s (4 s). The agent re-plans at every simulator step (4 Hz); the simulator's iLQR
  tracker follows the plan and only its first command is executed.
- **Start-up**: the first 1.5 s have fewer than 4 real frames. The paper uses `LADRIVE_INIT=pad`: the model is queried
  from the first step and the missing context repeats the first frame and pose. (`warmup` sends a slow straight plan
  instead; it scores clearly worse on AlpaSim.)
- A failure on the agent side sends an empty plan (the simulator ends the episode instead of blocking) and writes
  `ladrive_crash.json` into the episode folder.

## `--as_drivor_paper`

HUGSIM's simulator had several bugs fixed after the first published results. The garage keeps the fixes but can
restore the older behaviour; `--as_drivor_paper` reproduces the HUGSIM that the DrivoR paper's numbers (the ones
we compare with) were produced on: the tracker optimises for the plan's 0.5 s spacing, the plan scorer uses the
earlier collision box, each plan is judged from the pose one step after it was made, the episode is capped at 400
steps, and upstream's attackers are used; the heading fix (HUGSIM PR #57) is kept. Details are in the garage README
("Scoring"). Scores from runs with and without the flag are not comparable. Keep the episodes of such a run in an
output folder of their own.

## Setup

**1. Simulator and data.** Follow the garage README (`Installation`, `Data Preparation`, `Benchmark sets`):

```bash
git clone https://github.com/valeoai/HUGSIM_garage.git && cd HUGSIM_garage && git checkout ddd0ef6
# environment: pixi, see the garage README. On aarch64 (no pixi wheels) we used uv with Python 3.11,
#   torch 2.6.0+cu126 and numpy 1.26.4; the sim side needs CUDA 12 libraries (tinycudann / gsplat).
python prepare_benchmark.py --root /data/hugsim --from-hf        # about 41 GB of scenes and vehicles
python prepare_benchmark.py --root /data/hugsim --verify
export HUGSIM_DATA=/data/hugsim HUGSIM_OUT=/data/hugsim_runs
export NUSCENES_RAW=/data/nuscenes     # raw nuScenes, only read by scenarios with load_HD_map: true
```

**2. Policy environment.** The LaDrive environment of [installation.md](installation.md). The agent needs only the
`ladrive` package (no NAVSIM devkit) and a checkpoint; released checkpoints name their agent config and contain the
VFM weights, so nothing else is downloaded.

`prepare_benchmark.py` also links the HD-map cache into `~/.unified_data_cache`; the simulator must run under the
`HOME` that holds this link (if you change `HOME`, set `HUGSIM_REAL_HOME` to your real home; the launcher restores it
for the agent). A full run of the 436 episodes took 33-47 minutes on one node with 4 GPUs and 12 parallel episodes
(about 80 s per episode while sharing a GPU).

## Run one episode

```bash
export LADRIVE_CKPT=/path/to/checkpoints/ladrive_vjepa/model.ckpt
export LADRIVE_PYTHON=/path/to/ladrive_env/bin/python
export LADRIVE_INIT=pad
cd HUGSIM_garage
SCEN=$HUGSIM_DATA/HUGSIM/ss/scenarios/official436/nuscenes/<scenario>.yaml
python closed_loop.py --scenario_path $SCEN \
    --base_path ./configs/sim/nuscenes_base.yaml --camera_path ./configs/sim/nuscenes_camera.yaml \
    --kinematic_path ./configs/sim/kinematic.yaml \
    --ad ladrive --ad_path /path/to/LaDrive/hugsim/ladrive_agent.sh --ad_cuda 0 \
    --output_dir $HUGSIM_OUT/nuscenes_ --as_drivor_paper
```

`--ad_path` is the launcher; the agent name (`ladrive`) is appended to `--output_dir`, so the episode folder is
`$HUGSIM_OUT/nuscenes_ladrive/<scene>_<difficulty>.../`. Use the matching `<dataset>_base.yaml` and
`<dataset>_camera.yaml` for kitti360, waymo and pandaset. The folder holds `eval.json` (NC, DAC, TTC, comfort, PDMS,
route completion and HD-Score of the episode), `video.mp4` and `ladrive_plans.json` (the plans of every step).

### Smaller outputs: `--outputs scoring`

By default (`--outputs full`) an episode folder holds about 50 MB: the two point clouds `ground.ply` and
`scene.ply`, `infos.pkl` and a `video.mp4`; a full run is about 20 GB. Add `--outputs scoring` to the
`closed_loop.py` call (or to `HUGSIM_ARGS`) to write only what scoring needs: cropped point clouds (about 3 MB), no
`infos.pkl`, and no video unless you also pass `--video`. HUGSIM's scoring then takes about 3 s per episode instead of
53 s (the garage's measurement). According to the garage README the scores are identical in practice; the GPU
collision check can differ at the float32 rounding of a point lying exactly on a box face. `hugsim/aggregate.py` works
on both, because it only needs `eval.json` and `ladrive_plans.json`.

The paper's runs used the default (`full`). We have not run LaDrive with `--outputs scoring`, so compare a run made
with it against a `full` run before mixing the two in a table.

## Run the 436 scenarios

The garage runs the scenarios of a dataset one after the other (`run_dataset.sh <agent> <dataset> <sim_cuda> <ad_cuda>`)
and has a parallel runner (`run_benchmark.py`); see its README ("Agents", "Scoring"). To run LaDrive with the garage's
scripts, give it an agent name of its own and the flag:

```bash
export HUGSIM_AD_LADRIVE=/path/to/LaDrive/hugsim/ladrive_agent.sh      # the launcher of the agent called "ladrive"
HUGSIM_ARGS="--as_drivor_paper" ./run_all.sh ladrive 0 0               # all four datasets, GPU 0 for simulator and agent
# optional, smaller outputs and faster scoring (see above): HUGSIM_ARGS="--as_drivor_paper --outputs scoring"
```

Run several workers on different GPUs (`forward` and `reverse` scenario order) to finish sooner; episodes that already
have an `eval.json` are skipped, so a run can be resumed. The paper's runs used a pool of 8 episodes per GPU on 4
GPUs, one process per scenario (HUGSIM must not run two scenarios in one process).

## Score

```bash
python hugsim/aggregate.py --root $HUGSIM_OUT --agent ladrive --out hugsim_ladrive.json
```

The script reads the `eval.json` of every episode of the agent and prints NC, DAC, TTC, comfort, PDMS, route
completion and HD-Score with the paper's aggregation: inside each difficulty level the scenarios of each dataset are
averaged, then the four datasets, and the overall number weights the levels by their scenario counts (80/157/96/103).
It also prints the HD-Score by difficulty and by dataset and two alternative aggregations. Episodes whose agent
crashed or did not finish are listed and left out of the means, so complete the run before comparing. The script
reproduces the stored result of one of our full runs exactly (HD-Score 0.5005).

The garage also has `aggregate_benchmark.py` and `score_realized.py`, which report two other HD-Score variants
(of the realized trajectory). The paper uses HUGSIM's own HD-Score of the planned trajectory, `eval.json`'s `hdscore`.

## Expected numbers

HD-Score x 100 on the 436 scenarios with the protocol above (mean ± sample std over 3 training seeds; LaDrive+ is a
single run). Repeating the same checkpoint changes the HD-Score by about 1 point.

| model | HD-Score | route completion |
|---|---|---|
| LaDrive (DINOv2-B) | 48.5 ± 0.9 | 58.3 ± 1.1 |
| LaDrive (V-JEPA 2.1-L) | 48.6 ± 1.2 | 58.0 ± 1.0 |
| LaDrive+ (V-JEPA 2.1-L) | 54.3 | 63.1 |

## What has been tested

- One episode through the cleaned-up agent (`ladrive_agent.py` with a released checkpoint, `pad` start-up,
  `--as_drivor_paper`, nuScenes `scene-0013_easy_00`): it completes with HD-Score 0.9965, against 0.9964 for the
  research-code agent on the same scene.
- `hugsim/aggregate.py` on a full run of the research code (HD-Score 0.5005, by-difficulty numbers identical).
- The 436 scenarios with the cleaned-up agent (`ladrive_vjepa` checkpoint, `pad` start-up, `--as_drivor_paper`, one
  GPU, a pool of 3-8 parallel episodes started with `xargs`): all 436 scored, HD-Score 48.5 and route completion
  58.1, against 48.6 ± 1.2 and 58.0 ± 1.0 (3 training seeds) in the paper.
- Not run: the garage's own `run_all.sh` / `run_benchmark.py` with the launcher. The paper numbers were produced with
  the research-code agent (same preprocessing and protocol) and our own pool launcher.
