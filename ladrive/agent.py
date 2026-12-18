"""LaDrive as a NAVSIM agent: training (through ladrive/train.py) and evaluation (NAVSIM v1 and v2 scorers).

The same class runs against both devkits; whichever `navsim` package is on PYTHONPATH is used.
"""
import inspect
from typing import Dict, List

import pytorch_lightning as pl
import torch
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, SensorConfig, Trajectory

from .checkpoint import has_vfm_weights, load_weights
from .features import LaDriveFeatureBuilder, LaDriveTargetBuilder
from .model import NUM_CONTEXT_FRAMES, NUM_FUTURE_FRAMES, LaDriveModel


class LaDriveAgent(AbstractAgent):
    def __init__(
        self,
        trajectory_sampling: TrajectorySampling,
        model: Dict,                  # LaDriveModel arguments (see ladrive/model.py)
        checkpoint_path=None,         # evaluation: LaDrive checkpoint (released or written by training)
        infer_steps=1,                # evaluation: Euler steps of the flow (1 = single forward pass)
        amp_dtype="bf16",             # evaluation: autocast dtype (bf16 | fp16 | null for float32)
        lr=6.4e-4,                    # training: AdamW, linear warm-up then cosine decay to 0
        weight_decay=0.2,
        warmup_fraction=0.1,
        max_steps=26600,
    ):
        # NAVSIM v2's AbstractAgent takes trajectory_sampling, v1's does not
        if "trajectory_sampling" in inspect.signature(AbstractAgent.__init__).parameters:
            super().__init__(trajectory_sampling, requires_scene=False)
        else:
            super().__init__(requires_scene=False)
            self._trajectory_sampling = trajectory_sampling
        self._checkpoint_path = checkpoint_path
        self._infer_steps = int(infer_steps)
        self._amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, None: None}[amp_dtype]
        self._lr, self._weight_decay = lr, weight_decay
        self._warmup_fraction, self._max_steps = warmup_fraction, max_steps

        model = dict(model)
        self._vfm_pretrained = True
        if checkpoint_path:   # feature statistics (and usually the VFM weights) come from the checkpoint
            self._vfm_pretrained = not has_vfm_weights(checkpoint_path)
            model.update(load_vfm_weights=self._vfm_pretrained, feat_stats_path=None)
        self.model = LaDriveModel(**model)
        self._img_size = self.model.vfm.img_size

    def name(self) -> str:
        return self.__class__.__name__

    def initialize(self) -> None:
        if self._checkpoint_path:
            load_weights(self.model, self._checkpoint_path, vfm_pretrained=self._vfm_pretrained)
        if torch.cuda.is_available():
            self.model.cuda()
        self.model.eval()

    def get_sensor_config(self) -> SensorConfig:
        # front camera of the history frames (features) and of the future frames (training targets)
        return SensorConfig(cam_f0=list(range(NUM_CONTEXT_FRAMES + NUM_FUTURE_FRAMES)), cam_l0=False, cam_l1=False,
                            cam_l2=False, cam_r0=False, cam_r1=False, cam_r2=False, cam_b0=False, lidar_pc=False)

    def get_feature_builders(self):
        return [LaDriveFeatureBuilder(self._img_size)]

    def get_target_builders(self):
        return [LaDriveTargetBuilder(self._img_size, NUM_FUTURE_FRAMES)]

    # ------------------------------------------------------------------------------------------------- training
    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {}   # all training compute needs the targets, so it happens in compute_loss

    def compute_loss(self, features, targets, predictions) -> Dict[str, torch.Tensor]:
        return self.model.loss(
            frames=torch.cat([features["past_frames"], targets["future_frames"]], dim=1),
            actions=torch.cat([features["past_actions"], targets["future_actions"]], dim=1),
            velocity=features["velocity"], acceleration=features["acceleration"],
            driving_command=features["driving_command"],
        )

    def get_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self._lr, betas=(0.9, 0.95), weight_decay=self._weight_decay)
        warmup = int(self._warmup_fraction * self._max_steps)
        # LinearLR's default start factor is 1/3: the warm-up ramps the lr from lr/3 to lr
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            [torch.optim.lr_scheduler.LinearLR(optimizer, total_iters=warmup),
             torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(self._max_steps - warmup, 1))],
            milestones=[warmup],
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1}}

    def get_training_callbacks(self) -> List[pl.Callback]:
        return [pl.callbacks.ModelCheckpoint(save_last=True, save_top_k=1, monitor="val/loss", mode="min")]

    # ------------------------------------------------------------------------------------------------- inference
    def compute_trajectory(self, agent_input: AgentInput, scene=None) -> Trajectory:
        self.eval()
        device = next(self.model.parameters()).device
        f = {k: v.unsqueeze(0).to(device) for k, v in self.get_feature_builders()[0].compute_features(agent_input).items()}
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=self._amp_dtype,
                                             enabled=self._amp_dtype is not None and device.type == "cuda"):
            deltas = self.model.plan(f["past_frames"], f["past_actions"], f["velocity"], f["acceleration"],
                                     f["driving_command"], steps=self._infer_steps)
        poses = torch.cumsum(deltas.float()[0, : self._trajectory_sampling.num_poses], dim=0)
        return Trajectory(poses.cpu().numpy(), self._trajectory_sampling)
