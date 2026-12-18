from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from common import git_head, load_config, python_command, runtime_root, write_json
from doctor import collect


DATASET_FILES = {
    "pusht": "pusht_expert_train.h5",
    "cube": "cube_single_expert.h5",
    "reacher": "reacher.h5",
    "tworoom": "tworoom.h5",
}


def run_id(task: str, planner: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"eval-{task}-{planner}-{stamp}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a provenance-captured official checkpoint evaluation.")
    parser.add_argument("--root", help="Runtime root; defaults to JEPA_AUDIT_ROOT")
    parser.add_argument("--task", choices=tuple(DATASET_FILES), default="reacher")
    parser.add_argument("--planner", choices=("direct", "guarded_a", "cem"), default="direct")
    parser.add_argument("--model", choices=("intact", "lewm"), default="intact")
    parser.add_argument("--training", choices=("four_task", "single_task"), default="four_task")
    parser.add_argument("--checkpoint-seed", type=int, default=3072)
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        help="Evaluate a freshly trained export instead of the published checkpoint",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 42])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--run-name")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.model == "intact" and args.planner == "cem":
        parser.error("INTACT should use direct or guarded_a")
    if args.model == "lewm" and args.planner != "cem":
        parser.error("LeWM should use cem")

    root = runtime_root(args.root)
    upstream = root / "upstream" / "SADL"
    artifacts = root / "artifacts"
    dataset = artifacts / "datasets" / DATASET_FILES[args.task]
    checkpoint = (
        args.checkpoint_path.expanduser().resolve()
        if args.checkpoint_path
        else artifacts
        / "checkpoints"
        / args.model
        / args.training
        / f"seed{args.checkpoint_seed}"
        / args.task
    )
    cfg = load_config()
    if git_head(upstream) != cfg["upstream"]["commit"]:
        raise SystemExit("Pinned upstream is missing or at the wrong commit; run prepare_upstream.py.")
    if not dataset.is_file():
        raise SystemExit(f"Dataset missing: {dataset}; run fetch_artifacts.py first.")
    if not (checkpoint / "weights_epoch_1.pt").is_file():
        raise SystemExit(f"Checkpoint missing: {checkpoint}; run fetch_artifacts.py first.")

    name = args.run_name or run_id(args.task, args.planner)
    output_dir = root / "results" / "runs" / name
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"Run directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "result.json"
    command = [
        python_command(),
        str(upstream / "evaluate.py"),
        "--checkpoint",
        str(checkpoint),
        "--task",
        args.task,
        "--data-dir",
        str(artifacts / "datasets"),
        "--planner",
        args.planner,
        "--seeds",
        *(str(seed) for seed in args.seeds),
        "--episodes",
        str(args.episodes),
        "--gpu",
        args.gpu,
        "--output",
        str(result_path),
    ]
    metadata = {
        "kind": "fresh-training-evaluation" if args.checkpoint_path else "checkpoint-verification",
        "label": "smoke" if args.episodes < 100 or args.seeds != [0, 1, 42] else "paper-protocol",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "upstream_commit": git_head(upstream),
        "huggingface_revision": cfg["huggingface"]["revision"],
        "arguments": vars(args),
    }
    write_json(output_dir / "run.json", metadata)
    write_json(output_dir / "environment.json", collect(root))
    print(shlex.join(command))
    if args.dry_run:
        return
    env = os.environ.copy()
    env.setdefault("HF_HOME", str(root / "cache" / "huggingface"))
    env.setdefault("HF_XET_CACHE", str(root / "cache" / "huggingface" / "xet"))
    env.setdefault("TORCH_HOME", str(root / "cache" / "torch"))
    env.setdefault("XDG_CACHE_HOME", str(root / "cache"))
    with (output_dir / "console.log").open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=upstream, stdout=log, stderr=subprocess.STDOUT, env=env)
    if completed.returncode:
        tail = (output_dir / "console.log").read_text(encoding="utf-8", errors="replace")[-4000:]
        print(tail, file=sys.stderr)
        raise SystemExit(f"Evaluation failed; see {output_dir / 'console.log'}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    print(f"Success rate: {result['success_rate']:.2f}%")
    print(f"Run bundle: {output_dir}")


if __name__ == "__main__":
    main()

