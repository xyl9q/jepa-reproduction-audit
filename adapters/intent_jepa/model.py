from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info, get_robot_state_schema

from intent_jepa.data import Normalization, image_tensor
from intent_jepa.model import IntentJEPA, ModelConfig


CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


class Model(ModelTemplate):
    """Causal chunked policy served through XPolicyLab.

    The only goal input is the training-only reference serialized in the run
    directory. No simulator future observation or expert action is available.
    """

    def __init__(self, model_cfg):
        if model_cfg.get("action_type") != "joint":
            raise ValueError("intent_jepa currently supports only joint actions")
        self.run = Path(os.path.expandvars(os.path.expanduser(model_cfg["ckpt_name"]))).resolve()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        contract = json.loads((self.run / "contract.json").read_text(encoding="utf-8"))
        checkpoint = torch.load(self.run / "last.pt", map_location="cpu")
        config_values = checkpoint["config"]
        config_values["blocks"] = tuple(config_values["blocks"])
        self.policy = IntentJEPA(ModelConfig(**config_values))
        self.policy.load_state_dict(checkpoint["model"])
        self.policy.to(self.device).eval()

        self.normalization = Normalization.from_json(self.run / "normalization.json")
        self.state_mean = np.asarray(self.normalization.state_mean, dtype=np.float32)
        self.state_std = np.asarray(self.normalization.state_std, dtype=np.float32)
        self.action_mean = np.asarray(self.normalization.action_mean, dtype=np.float32)
        self.action_std = np.asarray(self.normalization.action_std, dtype=np.float32)
        self.action_low = np.asarray(self.normalization.action_low, dtype=np.float32)
        self.action_high = np.asarray(self.normalization.action_high, dtype=np.float32)
        if self.action_low.shape != (14,) or self.action_high.shape != (14,):
            raise ValueError("checkpoint lacks the 14-D training action bounds required for safe evaluation")

        goal = torch.load(self.run / "goal_reference.pt", map_location="cpu")
        size = int(contract["arguments"]["image_size"])
        self.goal_images = torch.stack(
            [image_tensor(image.numpy(), size) for image in goal["images_rgb_uint8"]]
        ).unsqueeze(0).to(self.device)
        goal_state = (goal["state"].numpy().astype(np.float32) - self.state_mean) / self.state_std
        self.goal_state = torch.from_numpy(goal_state).unsqueeze(0).to(self.device)
        self.image_size = size

        dimensions = get_robot_action_dim_info(model_cfg["env_cfg_type"])
        self.schema = get_robot_state_schema("joint", dimensions)
        if list(self.schema.values()) != [6, 1, 6, 1]:
            raise ValueError(f"expected aloha-agilex 6+1+6+1 joint schema, got {self.schema}")
        self.observation = None
        self.previous_raw = np.zeros(14, dtype=np.float32)

    def update_obs(self, obs):
        self.observation = obs

    def _state(self) -> np.ndarray:
        if self.observation is None:
            raise RuntimeError("get_action called before update_obs")
        state = self.observation["state"]
        values = [np.asarray(state[key], dtype=np.float32).reshape(-1) for key in self.schema]
        packed = np.concatenate(values)
        if packed.shape != (14,):
            raise ValueError(f"expected 14-D robot state, got {packed.shape}")
        return packed

    def _images(self) -> torch.Tensor:
        vision = self.observation["vision"]
        images = [image_tensor(np.asarray(vision[name]["color"]), self.image_size) for name in CAMERAS]
        return torch.stack(images).unsqueeze(0).to(self.device)

    def _unpack_action(self, values: np.ndarray) -> dict[str, np.ndarray]:
        output = {}
        offset = 0
        for key, width in self.schema.items():
            output[key] = values[offset : offset + width].copy()
            offset += width
        return output

    def get_action(self):
        raw_state = self._state()
        state = torch.from_numpy((raw_state - self.state_mean) / self.state_std).unsqueeze(0).to(self.device)
        previous = torch.from_numpy(
            (self.previous_raw - self.action_mean) / self.action_std
        ).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            normalized = self.policy.policy_action(
                self._images(), state, self.goal_images, self.goal_state, previous
            )[0].float().cpu().numpy()
        actions = normalized * self.action_std + self.action_mean
        actions = np.clip(actions, self.action_low, self.action_high)
        if not np.isfinite(actions).all():
            raise RuntimeError("policy produced a non-finite action")
        self.previous_raw = actions[-1].copy()
        return [self._unpack_action(action) for action in actions]

    def reset(self):
        self.observation = None
        self.previous_raw = np.zeros(14, dtype=np.float32)
