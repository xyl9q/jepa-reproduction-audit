from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil

from common import human_bytes, load_config, runtime_root


def file_digest(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_prefix(model: str, training: str, seed: int, task: str) -> str:
    return f"checkpoints/{model}/{training}/seed{seed}/{task}"


def requested_patterns(args: argparse.Namespace, cfg: dict) -> tuple[list[str], list[dict]]:
    patterns: list[str] = []
    expected: list[dict] = []
    if args.checkpoint:
        prefix = checkpoint_prefix(args.model, args.training, args.seed, args.task)
        patterns.append(f"{prefix}/*")
        for path, metadata in cfg["checkpoint"]["known_files"].items():
            if path.startswith(prefix + "/"):
                expected.append({"path": path, **metadata})
    for task in args.datasets:
        metadata = cfg["datasets"][task]
        patterns.append(metadata["path"])
        expected.append(metadata)
    return patterns, expected


def preflight(destination: Path, expected: list[dict]) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    missing = 0
    for metadata in expected:
        path = destination / metadata["path"]
        if not path.exists() or path.stat().st_size != metadata["bytes"]:
            missing += metadata["bytes"]
    free = shutil.disk_usage(destination).free
    reserve = max(5 * 1024**3, int(missing * 0.05))
    print(f"Missing known artifacts: {human_bytes(missing)}")
    print(f"Free space: {human_bytes(free)}; required with reserve: {human_bytes(missing + reserve)}")
    if free < missing + reserve:
        raise SystemExit("Insufficient free space on the selected data disk.")


def verify(destination: Path, expected: list[dict], hashes: bool) -> None:
    for metadata in expected:
        path = destination / metadata["path"]
        if not path.is_file():
            raise SystemExit(f"Missing expected artifact: {path}")
        size = path.stat().st_size
        if size != metadata["bytes"]:
            raise SystemExit(f"Wrong size for {path}: expected {metadata['bytes']}, got {size}")
        if hashes:
            actual = file_digest(path)
            if actual != metadata["sha256"]:
                raise SystemExit(f"SHA-256 mismatch for {path}: {actual}")
        print(f"verified {path} ({human_bytes(size)})" + (" + SHA-256" if hashes else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pinned official SADL datasets/checkpoints.")
    parser.add_argument("--root", help="Runtime root; defaults to JEPA_AUDIT_ROOT")
    parser.add_argument("--datasets", nargs="*", choices=("pusht", "cube", "reacher", "tworoom"), default=[])
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--model", choices=("intact", "lewm"), default="intact")
    parser.add_argument("--training", choices=("four_task", "single_task"), default="four_task")
    parser.add_argument("--seed", type=int, default=3072)
    parser.add_argument("--task", choices=("pusht", "cube", "reacher", "tworoom"), default="reacher")
    parser.add_argument("--verify-sha256", action="store_true", help="Hash large files after download")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.datasets and not args.checkpoint:
        parser.error("request at least one --datasets task or --checkpoint")
    cfg = load_config()
    root = runtime_root(args.root)
    destination = root / "artifacts"
    os.environ.setdefault("HF_HOME", str(root / "cache" / "huggingface"))
    os.environ.setdefault("HF_XET_CACHE", str(root / "cache" / "huggingface" / "xet"))
    patterns, expected = requested_patterns(args, cfg)
    preflight(destination, expected)
    print("Patterns:")
    for pattern in patterns:
        print(f"  {pattern}")
    if args.dry_run:
        return

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub or run scripts/setup_autodl.sh first.") from exc

    hub = cfg["huggingface"]
    snapshot_download(
        repo_id=hub["repository"],
        revision=hub["revision"],
        allow_patterns=patterns,
        local_dir=destination,
    )
    verify(destination, expected, args.verify_sha256)


if __name__ == "__main__":
    main()

