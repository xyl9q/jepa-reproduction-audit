from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intent_jepa.data import (  # noqa: E402
    RoboTwinWindows,
    canonical_goal_episode,
    fit_normalization,
    goal_reference,
    load_index,
    spatial_split,
)
from intent_jepa.losses import DemandSupplyLoss, ObjectiveWeights, training_objective  # noqa: E402
from intent_jepa.model import IntentJEPA, ModelConfig  # noqa: E402


ABLATIONS = {
    "full": ObjectiveWeights(),
    "no_sadl": ObjectiveWeights(supply=0.0),
    "no_jepa": ObjectiveWeights(world=0.0),
    "goal_bc": ObjectiveWeights(world=0.0, action_local=0.0, endpoint=0.0, supply=0.0),
    "no_intent": ObjectiveWeights(world=0.0, action_local=0.0, endpoint=0.0, supply=0.0),
}

DEFAULT_MILESTONES = (1, 5, 10, 25, 50, 100)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def atomic_save(payload: object, target: Path) -> None:
    temporary = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the independent few-shot RoboTwin intent-JEPA study.")
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ablation", choices=tuple(ABLATIONS), default="full")
    parser.add_argument("--train-episodes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--split-seed", type=int, default=47)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--model-profile",
        choices=("research", "tiny"),
        default="research",
        help="tiny is only for pipeline smoke tests and cannot support a research claim",
    )
    parser.add_argument("--max-batches", type=int, help="Diagnostic-only cap per epoch")
    parser.add_argument("--log-every", type=int, default=5, help="Print batch progress every N updates")
    parser.add_argument(
        "--milestone-epochs",
        type=int,
        nargs="*",
        default=DEFAULT_MILESTONES,
        help="Save model-only snapshots at these one-based epochs",
    )
    args = parser.parse_args()
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be at least one")
    if args.log_every < 1:
        parser.error("--log-every must be at least one")
    if any(epoch < 1 for epoch in args.milestone_epochs):
        parser.error("--milestone-epochs must be positive")

    seed_everything(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "last.pt").exists() and not args.resume:
        raise SystemExit("output already contains last.pt; pass --resume or choose a new output directory")
    records = load_index(args.index)
    train_indices, test_indices = spatial_split(records, args.train_episodes, args.split_seed)
    goal_episode = canonical_goal_episode(records, train_indices)
    normalization_path = args.output / "normalization.json"
    normalization = fit_normalization(records, train_indices)
    normalization.to_json(normalization_path)
    torch.save(goal_reference(records, goal_episode), args.output / "goal_reference.pt")
    dataset = RoboTwinWindows(
        records,
        train_indices,
        image_size=args.image_size,
        action_horizon=args.action_horizon,
        stride=args.stride,
        normalization=normalization,
        goal_episode=goal_episode,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
        persistent_workers=args.workers > 0,
        drop_last=True,
    )
    config_values = {
        "action_horizon": args.action_horizon,
        "intent_mode": "none" if args.ablation == "no_intent" else "full",
    }
    if args.model_profile == "tiny":
        config_values.update(
            latent_dim=16,
            base_width=8,
            blocks=(1, 1, 1, 1),
            projector_hidden=32,
            dynamics_hidden=32,
            actor_hidden=32,
        )
    config = ModelConfig(**config_values)
    model = IntentJEPA(config)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    demand_supply = DemandSupplyLoss().to(device)
    weights = ABLATIONS[args.ablation]
    start_epoch = 0
    checkpoint_path = args.output / "last.pt"
    if args.resume and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1

    contract = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "model": asdict(config),
        "parameters": model.parameter_count(),
        "weights": asdict(weights),
        "train_indices": train_indices,
        "held_out_indices": test_indices,
        "goal_episode": goal_episode,
        "goal_contract": "fixed terminal observation from the training-set spatial medoid episode",
        "samples": len(dataset),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (args.output / "contract.json").write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    metrics_path = args.output / "metrics.jsonl"
    print(json.dumps({"event": "start", **contract}, ensure_ascii=False), flush=True)
    batches_per_epoch = min(len(loader), args.max_batches) if args.max_batches is not None else len(loader)
    milestone_epochs = {epoch for epoch in args.milestone_epochs if epoch <= args.epochs}
    total_updates = max((args.epochs - start_epoch) * batches_per_epoch, 1)
    completed_updates = 0
    run_started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        totals: dict[str, float] = {}
        started = time.perf_counter()
        for batch_index, batch in enumerate(loader):
            if args.max_batches is not None and batch_index >= args.max_batches:
                break
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items() if torch.is_tensor(value)}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                outputs = model(batch)
            # Capacity eigensolvers and the loss accumulation stay in FP32.
            with torch.autocast(device_type=device.type, enabled=False):
                outputs = {key: value.float() for key, value in outputs.items()}
                loss, metrics = training_objective(outputs, batch["action"].float(), demand_supply, weights)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + float(value)
            completed_updates += 1
            if (batch_index + 1) % args.log_every == 0 or batch_index + 1 == batches_per_epoch:
                elapsed = time.perf_counter() - run_started
                seconds_per_update = elapsed / max(completed_updates, 1)
                progress = {
                    "event": "progress",
                    "epoch": epoch + 1,
                    "epochs": args.epochs,
                    "batch": batch_index + 1,
                    "batches": batches_per_epoch,
                    "loss": float(metrics["loss"]),
                    "lr": optimizer.param_groups[0]["lr"],
                    "peak_gpu_memory_mib": (
                        round(torch.cuda.max_memory_allocated(device) / 1024**2, 1)
                        if device.type == "cuda"
                        else None
                    ),
                    "eta_minutes": round(
                        seconds_per_update * max(total_updates - completed_updates, 0) / 60,
                        2,
                    ),
                }
                print(json.dumps(progress), flush=True)
        scheduler.step()
        count = max(batches_per_epoch, 1)
        row = {
            "epoch": epoch,
            "seconds": time.perf_counter() - started,
            "lr": optimizer.param_groups[0]["lr"],
            **{key: value / count for key, value in totals.items()},
        }
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        atomic_save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "config": asdict(config),
            },
            checkpoint_path,
        )
        one_based_epoch = epoch + 1
        if one_based_epoch in milestone_epochs:
            atomic_save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "config": asdict(config),
                    "evidence": "preregistered-model-only-milestone",
                },
                args.output / f"epoch_{one_based_epoch:03d}.pt",
            )
        print(json.dumps(row), flush=True)
    (args.output / "COMPLETE.json").write_text(json.dumps({"epochs": args.epochs}, indent=2) + "\n")


if __name__ == "__main__":
    main()
