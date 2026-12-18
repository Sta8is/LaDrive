"""NAVSIM feature and target builders (they run in the data loader workers, on CPU).

Features (from AgentInput, i.e. what the agent sees at test time):
  past_frames      [4, 3, H, W]  front camera (cam_f0) of the 4 history frames, resized, ImageNet-normalised
  past_actions     [4, 3]        ego-motion deltas (dx, dy, dyaw) between consecutive history frames, in the frame
                                 of the current (last) frame; the first frame has no predecessor and copies the second
  velocity         [2], acceleration [2], driving_command [4] (one-hot) of the current frame
Targets (from the Scene, training only):
  future_frames    [8, 3, H, W]  front camera of the 8 future frames
  future_actions   [8, 3]        deltas between consecutive future poses (the first one from the current pose)
"""
from typing import Dict

import numpy as np
import torch

from navsim.common.dataclasses import AgentInput, Scene
from navsim.planning.training.abstract_feature_target_builder import AbstractFeatureBuilder, AbstractTargetBuilder

from .preprocess import prep_image


def past_actions(agent_input: AgentInput) -> torch.Tensor:
    poses = torch.stack([torch.tensor(s.ego_pose, dtype=torch.float32) for s in agent_input.ego_statuses])
    deltas = torch.cat([torch.zeros(1, 3), poses[1:] - poses[:-1]], dim=0)
    deltas[0] = deltas[1]
    return deltas


class LaDriveFeatureBuilder(AbstractFeatureBuilder):
    def __init__(self, img_size):
        self._img_size = tuple(img_size)

    def get_unique_name(self) -> str:
        return f"ladrive_features_{self._img_size[0]}x{self._img_size[1]}"

    def compute_features(self, agent_input: AgentInput) -> Dict[str, torch.Tensor]:
        ego = agent_input.ego_statuses[-1]
        return {
            "past_frames": torch.stack([prep_image(c.cam_f0.image, self._img_size) for c in agent_input.cameras]),
            "past_actions": past_actions(agent_input),
            "velocity": torch.tensor(ego.ego_velocity, dtype=torch.float32),
            "acceleration": torch.tensor(ego.ego_acceleration, dtype=torch.float32),
            "driving_command": torch.tensor(ego.driving_command, dtype=torch.float32),
        }


class LaDriveTargetBuilder(AbstractTargetBuilder):
    def __init__(self, img_size, num_future=8):
        self._img_size = tuple(img_size)
        self._num_future = num_future

    def get_unique_name(self) -> str:
        return f"ladrive_targets_{self._img_size[0]}x{self._img_size[1]}_{self._num_future}"

    def compute_targets(self, scene: Scene) -> Dict[str, torch.Tensor]:
        n_hist, N = scene.scene_metadata.num_history_frames, self._num_future
        poses = torch.tensor(np.asarray(scene.get_future_trajectory(num_trajectory_frames=N).poses[:N]), dtype=torch.float32)
        return {
            "future_actions": torch.cat([poses[:1], poses[1:] - poses[:-1]], dim=0),
            "future_frames": torch.stack([prep_image(scene.frames[n_hist + i].cameras.cam_f0.image, self._img_size)
                                          for i in range(N)]),
        }
