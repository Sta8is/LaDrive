"""LaDrive as a HUGSIM agent (policy side). Launched by hugsim/ladrive_agent.sh as `ladrive_agent.py <episode_dir>`.

Protocol (HUGSIM closed_loop.py): the simulator writes pickle((obs, info)) to <episode_dir>/obs_pipe and reads a
pickled plan from <episode_dir>/plan_pipe: a float array (N, 2), columns (right, forward) in the ego frame, row k
being the pose at (k + 1) * 0.5 s. pickle('Done') ends the episode. A None plan ends it early; the agent sends
one (and writes ladrive_crash.json) if anything fails here, so the simulator never blocks.

What the model sees (the NAVSIM format it was trained on):
  * the front camera only (CAM_FRONT), resized with PIL to the model's input size, ImageNet-normalised
  * 4 context frames 0.5 s apart. HUGSIM steps 0.25 s, so frames t, t-2, t-4, t-6 of a per-step buffer
  * past actions: the 4 ego poses (HUGSIM global poses) expressed in the current ego frame and differenced;
    the first entry copies the second (as in NAVSIM)
  * velocity [v, 0], acceleration [a_long, a_lat] (a_lat = v^2 tan(-steer) / wheelbase) in the ego frame
  * driving command, one-hot in NAVSIM order (left, straight, right, unknown); HUGSIM: 0 = right, 1 = left, 2 = forward
  * output: 8 action deltas at 0.5 s -> cumulative sum -> (x forward, y left, yaw); the plan sent back is (right, forward)
The model is queried at every simulator step (4 Hz); the simulator's controller follows the 4 s plan and re-plans.

Start-up (the first 1.5 s, fewer than 4 real context frames), set with LADRIVE_INIT:
  pad     (default, used for the paper) query the model from step 0; missing context = the first frame repeated
          with repeated poses (zero past motion)
  warmup  do not query the model; send a slow straight plan (LADRIVE_WARMUP_SPEED m/s, default 1.0) until 4 real frames exist
"""
import json
import math
import os
import pickle
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ladrive.checkpoint import build_model  # noqa: E402
from ladrive.preprocess import prep_image  # noqa: E402

CKPT = os.environ["LADRIVE_CKPT"]                         # LaDrive checkpoint (released format or a training checkpoint)
AGENT = os.environ.get("LADRIVE_AGENT") or None           # agent config name, only if the checkpoint does not name it
INIT = os.environ.get("LADRIVE_INIT", "pad")
WARMUP_SPEED = float(os.environ.get("LADRIVE_WARMUP_SPEED", "1.0"))
INFER_STEPS = int(os.environ.get("LADRIVE_INFER_STEPS", "1"))
assert INIT in ("pad", "warmup"), INIT

HUGSIM_TO_NAVSIM_CMD = {0: 2, 1: 0, 2: 1}                 # right -> idx 2, left -> idx 0, forward -> idx 1
WHEELBASE = 2.7                                           # the constant HUGSIM's closed_loop.py uses for lateral acceleration
STEPS_PER_CTX = 2                                         # simulator steps (0.25 s) between context frames (0.5 s)
NUM_CTX = 4


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class History:
    """Rolling per-simulator-step buffer of (preprocessed front image, global pose x, y, yaw)."""

    def __init__(self, img_size):
        self.img_size, self.frames, self.poses = img_size, [], []

    def push(self, rgb, ego_box):
        self.frames.append(prep_image(np.ascontiguousarray(rgb), self.img_size))
        self.poses.append((float(ego_box[0]), float(ego_box[1]), float(ego_box[6])))

    def ready(self):
        """May the model be queried? Always in `pad` mode, once 4 real frames exist in `warmup` mode."""
        return INIT == "pad" or len(self.frames) > (NUM_CTX - 1) * STEPS_PER_CTX

    def context(self):
        """The 4 context frames and their global poses, oldest first; missing history repeats the first step."""
        n, frames, poses = len(self.frames), [], []
        for k in range(NUM_CTX - 1, -1, -1):
            i = max(n - 1 - k * STEPS_PER_CTX, 0)
            frames.append(self.frames[i])
            poses.append(self.poses[i])
        return torch.stack(frames), poses


def to_current_frame(poses):
    """Global (x, y, yaw) list -> poses relative to the last one (x forward, y left, yaw counter-clockwise)."""
    cx, cy, cyaw = poses[-1]
    c, s = math.cos(cyaw), math.sin(cyaw)
    out = []
    for x, y, yaw in poses:
        dx, dy = x - cx, y - cy
        out.append((c * dx + s * dy, -s * dx + c * dy, wrap(yaw - cyaw)))
    return torch.tensor(out, dtype=torch.float32)


def warmup_plan():
    """Slow straight plan, (right, forward), 0.5 s apart."""
    return np.stack([np.zeros(8), WARMUP_SPEED * 0.5 * np.arange(1, 9)], axis=1)


def make_plan(model, hist, info, device):
    v = float(info["ego_velo"])
    frames, gposes = hist.context()
    rel = to_current_frame(gposes)                        # [4, 3] in the current ego frame
    deltas = torch.zeros_like(rel)
    deltas[1:] = rel[1:] - rel[:-1]
    deltas[0] = deltas[1]
    a_long = float(info.get("accelerate", 0.0))
    a_lat = v * v * math.tan(-float(info["ego_steer"])) / WHEELBASE
    cmd = torch.zeros(4)
    cmd[HUGSIM_TO_NAVSIM_CMD.get(int(info.get("command", 2)), 1)] = 1.0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model.plan(frames.unsqueeze(0).to(device), deltas.unsqueeze(0).to(device),
                         torch.tensor([[v, 0.0]], device=device), torch.tensor([[a_long, a_lat]], device=device),
                         cmd.unsqueeze(0).to(device), steps=INFER_STEPS)
    poses = torch.cumsum(out.float()[0], dim=0).cpu().numpy()      # [8, 3]: x forward, y left, yaw
    return np.stack([-poses[:, 1], poses[:, 0]], axis=1).astype(np.float64), poses


def main(out):
    obs_pipe, plan_pipe = os.path.join(out, "obs_pipe"), os.path.join(out, "plan_pipe")
    t0 = time.time()
    model = build_model(CKPT, AGENT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"agent ready in {time.time() - t0:.0f}s on {device}", flush=True)
    while not (os.path.exists(obs_pipe) and os.path.exists(plan_pipe)):
        time.sleep(0.5)
    hist, step, log = History(model.vfm.img_size), 0, []
    while True:
        with open(obs_pipe, "rb") as f:
            msg = pickle.loads(f.read())
        if isinstance(msg, str) and msg == "Done":
            print(f"simulator says Done after {step} steps", flush=True)
            break
        try:
            obs, info = msg
            hist.push(obs["rgb"]["CAM_FRONT"], info["ego_box"])
            if hist.ready():
                plan, poses = make_plan(model, hist, info, device)
            else:                                          # warm-up: creep ahead, do not query the model
                plan, poses = warmup_plan(), None
            log.append({"step": step, "v": float(info["ego_velo"]), "steer": float(info["ego_steer"]),
                        "cmd": int(info.get("command", -1)), "warmup": poses is None, "init": INIT,
                        "poses": None if poses is None else poses.tolist()})
        except BaseException as e:                         # never leave the simulator waiting
            with open(os.path.join(out, "ladrive_crash.json"), "w") as f:
                json.dump({"step": step, "error": repr(e), "traceback": traceback.format_exc()}, f, indent=1)
            with open(plan_pipe, "wb") as f:
                f.write(pickle.dumps(None))
            raise
        with open(plan_pipe, "wb") as f:
            f.write(pickle.dumps(plan))
        step += 1
    with open(os.path.join(out, "ladrive_plans.json"), "w") as f:
        json.dump(log, f)


if __name__ == "__main__":
    main(sys.argv[1])
