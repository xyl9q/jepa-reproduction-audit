from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


def _flatten_samples(values: torch.Tensor) -> torch.Tensor:
    return values.float().reshape(-1, values.shape[-1])


def excitation_capacity(values: torch.Tensor, *, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable finite-batch excitation proxy in [0, 1]."""
    values = _flatten_samples(values)
    centered = values - values.mean(dim=0, keepdim=True)
    centered_power = centered.square().mean()
    total_power = values.square().mean().clamp_min(eps)
    energy_fraction = (centered_power / total_power).clamp(0, 1)
    # The sample and feature Gram matrices have the same non-zero spectrum up
    # to a positive scale. Use the smaller one so held-out audits with thousands
    # of windows do not require an O(N^3) eigendecomposition.
    if values.shape[0] <= values.shape[1]:
        gram = centered @ centered.T / max(values.shape[-1], 1)
    else:
        gram = centered.T @ centered / max(values.shape[0], 1)
    eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0)
    probabilities = eigenvalues / eigenvalues.sum().clamp_min(eps)
    entropy = -(probabilities * probabilities.clamp_min(eps).log()).sum()
    maximum_rank = max(min(values.shape[0] - 1, values.shape[1]), 1)
    rank_fraction = (entropy.exp() / maximum_rank).clamp(0, 1)
    return (energy_fraction * rank_fraction).clamp(0, 1), energy_fraction


def transfer_capacity(hidden: torch.Tensor, endpoint: torch.Tensor, *, ridge: float = 1e-3, eps: float = 1e-6) -> torch.Tensor:
    """Ridge kernel capacity of h -> stopgrad(z), differentiated only through h."""
    hidden = _flatten_samples(hidden)
    endpoint = _flatten_samples(endpoint).detach()
    hidden = hidden - hidden.mean(dim=0, keepdim=True)
    endpoint = endpoint - endpoint.mean(dim=0, keepdim=True)
    kernel = hidden @ hidden.T / max(hidden.shape[-1], 1)
    identity = torch.eye(kernel.shape[0], device=kernel.device, dtype=kernel.dtype)
    fitted = kernel @ torch.linalg.solve(kernel + ridge * identity, endpoint)
    residual = (endpoint - fitted).square().sum()
    total = endpoint.square().sum().clamp_min(eps)
    return (1 - residual / total).clamp(0, 1)


def sigreg_proxy(values: torch.Tensor, *, target_std: float = 1.0) -> torch.Tensor:
    """Endpoint distribution energy used for the controlled ablation.

    This is a compact variance/covariance proxy, not a reimplementation of the
    complete official SIGReg estimator.
    """
    values = _flatten_samples(values)
    centered = values - values.mean(dim=0, keepdim=True)
    std = torch.sqrt(centered.var(dim=0, unbiased=False) + 1e-4)
    variance = F.relu(target_std - std).square().mean()
    covariance = centered.T @ centered / max(values.shape[0] - 1, 1)
    off_diagonal = covariance - torch.diag_embed(torch.diagonal(covariance))
    decorrelation = off_diagonal.square().sum() / max(values.shape[1] ** 2, 1)
    return variance + 0.04 * decorrelation


class DemandSupplyLoss(nn.Module):
    """One-sided demand/supply bridge following the public SADL description.

    Demand is the geometric mean of endpoint regularity and endpoint
    excitation. Supply is the minimum of encoder excitation and h->z transfer.
    Endpoint quantities are detached, so the bridge acts on the encoder side.
    This compact estimator is an experimental implementation for our study;
    official SADL numbers must still use the official repository.
    """

    def __init__(self, eps: float = 1e-6, ridge: float = 1e-3) -> None:
        super().__init__()
        self.eps = eps
        self.ridge = ridge

    def forward(
        self, hidden: torch.Tensor, endpoint: torch.Tensor, endpoint_energy: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            output_excitation, output_energy_fraction = excitation_capacity(endpoint.detach(), eps=self.eps)
            regularity = torch.exp(-endpoint_energy.detach()).clamp(0, 1)
            demand = torch.sqrt(regularity * output_excitation)
        input_excitation, input_energy_fraction = excitation_capacity(hidden, eps=self.eps)
        transmission = transfer_capacity(hidden, endpoint, ridge=self.ridge, eps=self.eps)
        supply = torch.minimum(input_excitation, transmission)
        gap = F.relu(torch.log(demand + self.eps) - torch.log(supply + self.eps))
        return {
            "loss": gap.square(),
            "demand": demand.detach(),
            "supply": supply.detach(),
            "input_excitation": input_excitation.detach(),
            "output_excitation": output_excitation.detach(),
            "transmission": transmission.detach(),
            "input_centered_energy": input_energy_fraction.detach(),
            "output_centered_energy": output_energy_fraction.detach(),
        }


@dataclass(frozen=True)
class ObjectiveWeights:
    world: float = 1.0
    action_local: float = 1.0
    action_goal: float = 1.0
    endpoint: float = 0.015
    supply: float = 0.01


def training_objective(
    outputs: dict[str, torch.Tensor],
    target_action: torch.Tensor,
    supply_loss: DemandSupplyLoss,
    weights: ObjectiveWeights = ObjectiveWeights(),
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    endpoint_energy = sigreg_proxy(outputs["latent"])
    endpoint_energy = endpoint_energy + sigreg_proxy(outputs["successor"])
    endpoint_energy = endpoint_energy + sigreg_proxy(outputs["goal"])
    endpoint_energy = endpoint_energy / 3
    supply = supply_loss(outputs["hidden"], outputs["latent"], endpoint_energy)
    world = F.smooth_l1_loss(outputs["predicted_successor"], outputs["successor"].detach())
    local = F.smooth_l1_loss(outputs["local_action"], target_action)
    goal = F.smooth_l1_loss(outputs["goal_action"], target_action)
    total = (
        weights.world * world
        + weights.action_local * local
        + weights.action_goal * goal
        + weights.endpoint * endpoint_energy
        + weights.supply * supply["loss"]
    )
    metrics = {
        "loss": total.detach(),
        "world_loss": world.detach(),
        "local_action_loss": local.detach(),
        "goal_action_loss": goal.detach(),
        "endpoint_energy": endpoint_energy.detach(),
        "supply_loss": supply["loss"].detach(),
        **{f"sadl_{key}": value for key, value in supply.items() if key != "loss"},
    }
    return total, metrics
