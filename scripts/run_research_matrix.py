from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def registered_runs(matrix: dict) -> list[tuple[str, int, int]]:
    primary = int(matrix["primary_episode_count"])
    seeds = [int(seed) for seed in matrix["training_seeds"]]
    runs = [
        (ablation, primary, seed)
        for ablation in matrix["ablations"]
        for seed in seeds
    ]
    runs.extend(
        ("full", count, seed)
        for count in matrix["train_episode_counts"]
        if int(count) != primary
        for seed in seeds
    )
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run every preregistered intent-JEPA training condition.")
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, default=ROOT / "config" / "research_matrix.json")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()

    matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
    args.output_root.mkdir(parents=True, exist_ok=True)
    failures = []
    for ablation, episodes, seed in registered_runs(matrix):
        name = f"{ablation}_n{episodes}_s{seed}"
        output = args.output_root / name
        command = [
            sys.executable,
            str(ROOT / "scripts" / "train_research.py"),
            "--index", str(args.index),
            "--output", str(output),
            "--ablation", ablation,
            "--train-episodes", str(episodes),
            "--seed", str(seed),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--workers", str(args.workers),
            "--image-size", str(args.image_size),
            "--action-horizon", str(args.action_horizon),
            "--stride", str(args.stride),
            "--device", args.device,
        ]
        if args.resume:
            command.append("--resume")
        if (output / "COMPLETE.json").exists():
            print(json.dumps({"event": "skip-complete", "run": name}), flush=True)
            continue
        print(json.dumps({"event": "command", "run": name, "command": command}), flush=True)
        if args.dry_run:
            continue
        output.mkdir(parents=True, exist_ok=True)
        started = datetime.now(timezone.utc).isoformat()
        log_path = output / "matrix_console.log"
        with log_path.open("a", encoding="utf-8") as log:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return_code = process.wait()
        status = {
            "run": name,
            "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "return_code": return_code,
            "command": command,
            "log": str(log_path),
        }
        (output / "matrix_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        if return_code:
            failures.append(status)
            if args.fail_fast:
                break

    summary = {"registered_runs": len(registered_runs(matrix)), "failures": failures}
    (args.output_root / "matrix_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit(f"{len(failures)} registered run(s) failed; see matrix_summary.json")


if __name__ == "__main__":
    main()
