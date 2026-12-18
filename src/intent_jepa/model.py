from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride, 1, bias=False)
        self.norm1 = nn.GroupNorm(min(32, channels), channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.norm2 = nn.GroupNorm(min(32, channels), channels)
        self.skip = (
            nn.Identity()
            if stride == 1 and in_channels == channels
            else nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride, bias=False),
                nn.GroupNorm(min(32, channels), channels),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = F.silu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return F.silu(x + residual)


class VisualEncoder(nn.Module):
    """ResNet-18-sized encoder trained from scratch; no frozen/pretrained path."""

    def __init__(self, base_width: int = 64, blocks: Sequence[int] = (2, 2, 2, 2)) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, base_width, 7, 2, 3, bias=False),
            nn.GroupNorm(min(32, base_width), base_width),
            nn.SiLU(),
            nn.MaxPool2d(3, 2, 1),
        )
        stages = []
        current = base_width
        for index, count in enumerate(blocks):
            width = base_width * 2**index
            stage = []
            for block_index in range(count):
                stride = 2 if index and block_index == 0 else 1
                stage.append(BasicBlock(current, width, stride))
                current = width
            stages.append(nn.Sequential(*stage))
        self.stages = nn.ModuleList(stages)
        self.output_dim = current

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.stem(images)
        for stage in self.stages:
            x = stage(x)
        return F.adaptive_avg_pool2d(x, 1).flatten(1)


class MultiViewEncoder(nn.Module):
    def __init__(self, encoder: VisualEncoder, state_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.view_score = nn.Sequential(
            nn.Linear(encoder.output_dim, max(32, encoder.output_dim // 4)),
            nn.SiLU(),
            nn.Linear(max(32, encoder.output_dim // 4), 1),
        )
        self.fuse = nn.Sequential(
            nn.Linear(encoder.output_dim + hidden_dim, encoder.output_dim),
            nn.LayerNorm(encoder.output_dim),
            nn.SiLU(),
        )
        self.output_dim = encoder.output_dim

    def forward(self, images: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if images.ndim != 5:
            raise ValueError(f"images must have shape [B,V,C,H,W], got {tuple(images.shape)}")
        batch, views = images.shape[:2]
        features = self.encoder(images.flatten(0, 1)).reshape(batch, views, -1)
        weights = self.view_score(features).softmax(dim=1)
        visual = (features * weights).sum(dim=1)
        hidden = self.fuse(torch.cat((visual, self.state_encoder(state)), dim=-1))
        return hidden, weights.squeeze(-1)


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, depth: int = 3) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current = input_dim
        for _ in range(depth - 1):
            layers.extend((nn.Linear(current, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()))
            current = hidden_dim
        layers.append(nn.Linear(current, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)


@dataclass(frozen=True)
class ModelConfig:
    state_dim: int = 14
    action_dim: int = 14
    action_horizon: int = 16
    latent_dim: int = 192
    base_width: int = 64
    blocks: tuple[int, int, int, int] = (2, 2, 2, 2)
    projector_hidden: int = 2048
    dynamics_hidden: int = 1280
    actor_hidden: int = 1280
    intent_mode: str = "full"


class IntentJEPA(nn.Module):
    """Visual JEPA with a shared local/goal intent-to-action operator.

    The local call uses the attached observed successor. The goal call uses a
    detached future goal, matching INTACT's asymmetric gradient contract.
    """

    def __init__(self, config: ModelConfig = ModelConfig()) -> None:
        super().__init__()
        if config.intent_mode not in {"full", "none"}:
            raise ValueError("intent_mode must be 'full' or 'none'")
        self.config = config
        backbone = VisualEncoder(config.base_width, config.blocks)
        state_hidden = min(192, backbone.output_dim)
        self.representation = MultiViewEncoder(backbone, config.state_dim, state_hidden)
        hidden_dim = self.representation.output_dim
        self.projector = MLP(hidden_dim, config.projector_hidden, config.latent_dim, depth=2)
        self.dynamics = MLP(
            config.latent_dim + config.action_dim * config.action_horizon,
            config.dynamics_hidden,
            config.latent_dim,
            depth=3,
        )
        actor_input = config.latent_dim * 3 + config.action_dim
        self.actor = MLP(
            actor_input,
            config.actor_hidden,
            config.action_dim * config.action_horizon,
            depth=3,
        )

    def encode(self, images: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden, view_weights = self.representation(images, state)
        latent = self.projector(hidden)
        return hidden, latent, view_weights

    def predict_future(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        flat_action = action.reshape(action.shape[0], -1)
        return self.dynamics(torch.cat((latent, flat_action), dim=-1))

    def act(self, latent: torch.Tensor, intent: torch.Tensor, previous_action: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat((latent, intent, latent * intent, previous_action), dim=-1)
        action = self.actor(inputs)
        return action.reshape(action.shape[0], self.config.action_horizon, self.config.action_dim)

    def policy_action(
        self,
        images: torch.Tensor,
        state: torch.Tensor,
        goal_images: torch.Tensor,
        goal_state: torch.Tensor,
        previous_action: torch.Tensor,
    ) -> torch.Tensor:
        """Causal deployment path using only the current and fixed goal observations."""
        _, current, _ = self.encode(images, state)
        _, goal, _ = self.encode(goal_images, goal_state)
        intent = goal - current
        if self.config.intent_mode == "none":
            intent = torch.zeros_like(intent)
        return self.act(current, intent, previous_action)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        hidden, current, weights = self.encode(batch["images"], batch["state"])
        next_hidden, successor, next_weights = self.encode(batch["next_images"], batch["next_state"])
        goal_hidden, goal, goal_weights = self.encode(batch["goal_images"], batch["goal_state"])

        predicted_successor = self.predict_future(current, batch["action"])
        local_intent = successor - current
        goal_intent = goal.detach() - current
        if self.config.intent_mode == "none":
            local_intent = torch.zeros_like(local_intent)
            goal_intent = torch.zeros_like(goal_intent)
        local_action = self.act(current, local_intent, batch["previous_action"])
        goal_action = self.act(current, goal_intent, batch["previous_action"])
        return {
            "hidden": hidden,
            "next_hidden": next_hidden,
            "goal_hidden": goal_hidden,
            "latent": current,
            "successor": successor,
            "goal": goal,
            "predicted_successor": predicted_successor,
            "local_action": local_action,
            "goal_action": goal_action,
            "view_weights": weights,
            "next_view_weights": next_weights,
            "goal_view_weights": goal_weights,
        }

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
