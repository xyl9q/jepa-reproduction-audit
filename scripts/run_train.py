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


TASK_FILES = {
    "pusht": "pusht_expert_train.h5",
    "cube": "cube_single_expert.h5",
    "reacher": "reacher.h5",
    "tworoom": "tworoom.h5",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one official four-GPU SADL training cell with provenance.")
    parser.add_argument("--root", help="Runtime root; defaults to JEPA_AUDIT_ROOT")
    parser.add_argument("--cell", default="INTACT_REACHER_S3072")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--run-name", help="Stable name enables resume; defaults to the cell name")
    parser.add_argument("--temporal-causal-bn", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = runtime_root(args.root)
    upstream = root / "upstream" / "SADL"
    cfg = load_config()
    if git_head(upstream) != cfg["upstream"]["commit"]:
        raise SystemExit("Pinned upstream is missing or at the wrong commit; run prepare_upstream.py.")
    matrix = json.loads((upstream / "src" / "matrix.json").read_text(encoding="utf-8"))
    if args.cell not in matrix:
        raise SystemExit(f"Unknown official training cell: {args.cell}")
    cell = matrix[args.cell]
    if len(args.gpus.split(",")) != cell["world_size"]:
        raise SystemExit(f"Cell needs {cell['world_size']} GPUs; got {args.gpus}")

    artifacts = root / "artifacts" / "datasets"
    manifest: dict = {}
    for task in cell["tasks"]:
        path = artifacts / TASK_FILES[task]
        if not path.is_file():
            raise SystemExit(f"Dataset missing for {task}: {path}")
        manifest[task] = {"train": str(path), "evaluation": str(path)}

    name = args.run_name or args.cell
    output_dir = root / "results" / "runs" / name
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "datasets.json"
    write_json(manifest_path, manifest)
    runs_dir = output_dir / "official_runs"
    command = [
        python_command(),
        str(upstream / "train.py"),
        "--cell",
        args.cell,
        "--gpus",
        args.gpus,
        "--datasets",
        str(manifest_path),
        "--runs",
        str(runs_dir),
    ]
    if args.temporal_causal_bn:
        command.append("--temporal-causal-bn")
    metadata = {
        "kind": "training-reproduction",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "upstream_commit": git_head(upstream),
        "huggingface_revision": cfg["huggingface"]["revision"],
        "cell_contract": cell,
        "arguments": vars(args),
    }
    write_json(output_dir / "run.json", metadata)
    write_json(output_dir / "environment.json", collect(root))
    print(shlex.join(command))
    if args.dry_run:
        return
    log_path = output_dir / "console.log"
    env = os.environ.copy()
    env.setdefault("HF_HOME", str(root / "cache" / "huggingface"))
    env.setdefault("HF_XET_CACHE", str(root / "cache" / "huggingface" / "xet"))
    env.setdefault("TORCH_HOME", str(root / "cache" / "torch"))
    env.setdefault("XDG_CACHE_HOME", str(root / "cache"))
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=upstream, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
            log.flush()
        code = process.wait()
    if code:
        raise SystemExit(f"Training failed; see {log_path}")
    print(f"Training bundle: {output_dir}")


if __name__ == "__main__":
    main()

