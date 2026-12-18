from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intent_jepa.losses import DemandSupplyLoss, excitation_capacity, training_objective  # noqa: E402
from intent_jepa.model import IntentJEPA, ModelConfig  # noqa: E402


class ResearchModelTests(unittest.TestCase):
    def batch(self, batch_size: int = 4) -> dict[str, torch.Tensor]:
        return {
            "images": torch.randn(batch_size, 2, 3, 32, 32),
            "next_images": torch.randn(batch_size, 2, 3, 32, 32),
            "goal_images": torch.randn(batch_size, 2, 3, 32, 32),
            "state": torch.randn(batch_size, 14),
            "next_state": torch.randn(batch_size, 14),
            "goal_state": torch.randn(batch_size, 14),
            "action": torch.randn(batch_size, 4, 14),
            "previous_action": torch.randn(batch_size, 14),
        }

    def tiny_model(self, intent_mode: str = "full") -> IntentJEPA:
        return IntentJEPA(
            ModelConfig(
                action_horizon=4,
                latent_dim=16,
                base_width=8,
                blocks=(1, 1, 1, 1),
                projector_hidden=32,
                dynamics_hidden=32,
                actor_hidden=32,
                intent_mode=intent_mode,
            )
        )

    def test_default_model_matches_public_scale(self) -> None:
        count = IntentJEPA().parameter_count()
        self.assertGreaterEqual(count, 17_500_000)
        self.assertLessEqual(count, 18_500_000)

    def test_forward_and_backward(self) -> None:
        model = self.tiny_model()
        batch = self.batch()
        outputs = model(batch)
        self.assertEqual(outputs["goal_action"].shape, (4, 4, 14))
        self.assertEqual(outputs["predicted_successor"].shape, (4, 16))
        loss, metrics = training_objective(outputs, batch["action"], DemandSupplyLoss())
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))
        self.assertIn("sadl_supply", metrics)

    def test_no_intent_is_goal_invariant_for_fixed_current(self) -> None:
        model = self.tiny_model(intent_mode="none").eval()
        batch = self.batch(batch_size=2)
        changed = dict(batch)
        changed["goal_images"] = torch.randn_like(batch["goal_images"]) * 10
        changed["goal_state"] = torch.randn_like(batch["goal_state"]) * 10
        with torch.no_grad():
            first = model(batch)["goal_action"]
            second = model(changed)["goal_action"]
        torch.testing.assert_close(first, second)

    def test_deployment_path_does_not_require_future_observation(self) -> None:
        model = self.tiny_model().eval()
        batch = self.batch(batch_size=2)
        with torch.no_grad():
            action = model.policy_action(
                batch["images"],
                batch["state"],
                batch["goal_images"],
                batch["goal_state"],
                batch["previous_action"],
            )
        self.assertEqual(action.shape, (2, 4, 14))

    def test_bridge_closes_at_joint_collapse(self) -> None:
        hidden = torch.zeros(8, 32, requires_grad=True)
        endpoint = torch.zeros(8, 16)
        result = DemandSupplyLoss()(hidden, endpoint, torch.tensor(1.0))
        self.assertLess(float(result["loss"].detach()), 1e-8)

    def test_capacity_handles_more_samples_than_features(self) -> None:
        capacity, energy = excitation_capacity(torch.randn(128, 16))
        self.assertTrue(torch.isfinite(capacity))
        self.assertTrue(torch.isfinite(energy))
        self.assertGreaterEqual(float(capacity), 0.0)
        self.assertLessEqual(float(capacity), 1.0)


if __name__ == "__main__":
    unittest.main()
