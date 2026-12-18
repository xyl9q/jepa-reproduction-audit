from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intent_jepa.data import Normalization, RoboTwinWindows, load_index, spatial_split  # noqa: E402
from intent_jepa.losses import excitation_capacity  # noqa: E402
from intent_jepa.model import IntentJEPA, ModelConfig  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline held-out audit for an intent-JEPA research checkpoint.")
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("last.pt"),
        help="Checkpoint path, absolute or relative to --run",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fisheye", action="store_true", help="Apply a deterministic camera-shift stress test")
    args = parser.parse_args()

    contract = json.loads((args.run / "contract.json").read_text(encoding="utf-8"))
    train_args = contract["arguments"]
    records = load_index(args.index)
    _, held_out = spatial_split(
        records,
        int(train_args["train_episodes"]),
        int(train_args.get("split_seed", 47)),
    )
    normalization = Normalization.from_json(args.run / "normalization.json")
    dataset = RoboTwinWindows(
        records,
        held_out,
        image_size=int(train_args["image_size"]),
        action_horizon=int(train_args["action_horizon"]),
        stride=int(train_args["stride"]),
        normalization=normalization,
        fisheye=args.fisheye,
        goal_episode=int(contract["goal_episode"]),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
    checkpoint_path = args.checkpoint if args.checkpoint.is_absolute() else args.run / args.checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config_values = checkpoint["config"]
    config_values["blocks"] = tuple(config_values["blocks"])
    model = IntentJEPA(ModelConfig(**config_values))
    model.load_state_dict(checkpoint["model"])
    device = torch.device(args.device)
    model.to(device).eval()
    action_error = 0.0
    world_cosine = 0.0
    batches = 0
    latents = []
    hidden = []
    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items() if torch.is_tensor(value)}
            outputs = model(batch)
            action_error += torch.mean(torch.abs(outputs["goal_action"] - batch["action"])).item()
            world_cosine += torch.nn.functional.cosine_similarity(
                outputs["predicted_successor"], outputs["successor"], dim=-1
            ).mean().item()
            latents.append(outputs["latent"].cpu())
            hidden.append(outputs["hidden"].cpu())
            batches += 1
    latent_capacity, latent_energy = excitation_capacity(torch.cat(latents))
    hidden_capacity, hidden_energy = excitation_capacity(torch.cat(hidden))
    result = {
        "evidence": "offline-held-out-diagnostic",
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]) + 1,
        "closed_loop_success": None,
        "fisheye_stress": args.fisheye,
        "held_out_episodes": held_out,
        "windows": len(dataset),
        "normalized_action_mae": action_error / max(batches, 1),
        "world_cosine": world_cosine / max(batches, 1),
        "latent_excitation_capacity": float(latent_capacity),
        "hidden_excitation_capacity": float(hidden_capacity),
        "latent_centered_energy": float(latent_energy),
        "hidden_centered_energy": float(hidden_energy),
        "warning": "Offline action error is not robot success. Closed-loop simulation is required for the main claim.",
    }
    checkpoint_label = checkpoint_path.stem
    default_name = f"eval_{'fisheye_' if args.fisheye else 'offline_'}{checkpoint_label}.json"
    target = args.output or args.run / default_name
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
