from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics


FINAL_KEYS = (
    "loss",
    "world_loss",
    "local_action_loss",
    "goal_action_loss",
    "endpoint_energy",
    "supply_loss",
    "sadl_demand",
    "sadl_supply",
    "sadl_input_centered_energy",
    "sadl_output_centered_energy",
)


def read_rows(path: Path) -> list[dict[str, float]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 100 or int(rows[-1]["epoch"]) != 99:
        raise ValueError(f"{path} is not a complete 100-epoch curve")
    return rows


def minimum(rows: list[dict[str, float]], key: str, start: int = 0) -> tuple[float, int]:
    value, epoch = min((float(row[key]), int(row["epoch"]) + 1) for row in rows[start:])
    return value, epoch


def main() -> None:
    parser = argparse.ArgumentParser(description="Build public, weight-free summaries of the research matrix.")
    parser.add_argument("--input", type=Path, required=True, help="Extracted formal-training report directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    curves = args.output / "curves"
    curves.mkdir(exist_ok=True)
    run_rows: list[dict[str, object]] = []
    manifests: dict[str, object] = {}

    for metrics_path in sorted(args.input.glob("*/metrics.jsonl")):
        run_name = metrics_path.parent.name
        contract = json.loads((metrics_path.parent / "contract.json").read_text(encoding="utf-8"))
        complete = json.loads((metrics_path.parent / "COMPLETE.json").read_text(encoding="utf-8"))
        rows = read_rows(metrics_path)
        final = rows[-1]
        hidden_min, hidden_epoch = minimum(rows, "sadl_input_centered_energy")
        latent_min, latent_epoch = minimum(rows, "sadl_output_centered_energy")
        hidden_warm_min, hidden_warm_epoch = minimum(rows, "sadl_input_centered_energy", start=5)
        latent_warm_min, latent_warm_epoch = minimum(rows, "sadl_output_centered_energy", start=5)
        arguments = contract["arguments"]
        published_curve = curves / f"{run_name}.jsonl"
        shutil.copyfile(metrics_path, published_curve)
        run_rows.append(
            {
                "run": run_name,
                "variant": arguments["ablation"],
                "train_episodes": int(arguments["train_episodes"]),
                "seed": int(arguments["seed"]),
                "epochs": int(complete["epochs"]),
                **{f"final_{key}": float(final[key]) for key in FINAL_KEYS},
                "minimum_hidden_energy": hidden_min,
                "minimum_hidden_energy_epoch": hidden_epoch,
                "minimum_latent_energy": latent_min,
                "minimum_latent_energy_epoch": latent_epoch,
                "post_warmup_minimum_hidden_energy": hidden_warm_min,
                "post_warmup_minimum_hidden_energy_epoch": hidden_warm_epoch,
                "post_warmup_minimum_latent_energy": latent_warm_min,
                "post_warmup_minimum_latent_energy_epoch": latent_warm_epoch,
                "epoch_compute_seconds": sum(float(row["seconds"]) for row in rows),
                "curve_sha256": hashlib.sha256(published_curve.read_bytes()).hexdigest(),
            }
        )
        public_arguments = {
            key: value
            for key, value in arguments.items()
            if key not in {"index", "output"}
        }
        manifests[run_name] = {
            "arguments": public_arguments,
            "model": contract["model"],
            "parameters": contract["parameters"],
            "weights": contract["weights"],
            "train_indices": contract["train_indices"],
            "held_out_indices": contract["held_out_indices"],
            "goal_episode": contract["goal_episode"],
            "goal_contract": contract["goal_contract"],
            "samples": contract["samples"],
            "torch": contract["torch"],
            "cuda": contract["cuda"],
            "gpu": contract["gpu"],
        }

    if len(run_rows) != 21:
        raise ValueError(f"expected 21 complete runs, found {len(run_rows)}")

    run_csv = args.output / "training_runs.csv"
    with run_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(run_rows[0]))
        writer.writeheader()
        writer.writerows(run_rows)

    group_rows = []
    groups = sorted({(str(row["variant"]), int(row["train_episodes"])) for row in run_rows})
    for variant, count in groups:
        members = [
            row for row in run_rows
            if row["variant"] == variant and row["train_episodes"] == count
        ]
        group: dict[str, object] = {
            "variant": variant,
            "train_episodes": count,
            "runs": len(members),
        }
        for key in (f"final_{name}" for name in FINAL_KEYS):
            values = [float(row[key]) for row in members]
            group[f"{key}_mean"] = statistics.mean(values)
            group[f"{key}_sample_std"] = statistics.stdev(values)
        group_rows.append(group)

    group_csv = args.output / "training_groups.csv"
    with group_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(group_rows[0]))
        writer.writeheader()
        writer.writerows(group_rows)

    (args.output / "run_manifest.json").write_text(
        json.dumps(manifests, indent=2) + "\n",
        encoding="utf-8",
    )
    matrix_summary = args.input / "matrix_summary.json"
    if matrix_summary.exists():
        shutil.copyfile(matrix_summary, args.output / "matrix_summary.json")
    print(f"published {len(run_rows)} curves to {args.output}")


if __name__ == "__main__":
    main()
