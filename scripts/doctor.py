from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import shutil
import subprocess
import sys

from common import git_head, human_bytes, load_config, runtime_root, write_json


def command_output(command: list[str]) -> str | None:
    try:
        return subprocess.run(
            command, check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        ).stdout.strip()
    except OSError:
        return None


def collect(root: Path) -> dict:
    cfg = load_config()
    upstream = root / "upstream" / "SADL"
    disk = shutil.disk_usage(root if root.exists() else root.parent)
    payload: dict = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "runtime_root": str(root),
        "disk": {"total": disk.total, "used": disk.used, "free": disk.free},
        "git": command_output(["git", "--version"]),
        "nvidia_smi": command_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,driver_version",
                "--format=csv,noheader",
            ]
        ),
        "upstream_expected": cfg["upstream"]["commit"],
        "upstream_actual": git_head(upstream),
    }
    try:
        import torch

        payload["torch"] = {
            "version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "devices": [
                {
                    "name": torch.cuda.get_device_name(i),
                    "total_memory": torch.cuda.get_device_properties(i).total_memory,
                    "capability": list(torch.cuda.get_device_capability(i)),
                }
                for i in range(torch.cuda.device_count())
            ],
        }
    except Exception as exc:  # diagnosis should survive a broken CUDA/PyTorch install
        payload["torch_error"] = repr(exc)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Record the machine and verify the pinned upstream checkout.")
    parser.add_argument("--root", help="Runtime root; defaults to JEPA_AUDIT_ROOT")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-gpus", type=int, default=0)
    args = parser.parse_args()
    root = runtime_root(args.root)
    root.mkdir(parents=True, exist_ok=True)
    payload = collect(root)
    expected = payload["upstream_expected"]
    actual = payload["upstream_actual"]
    if actual and actual != expected:
        raise SystemExit(f"Pinned upstream mismatch: expected {expected}, got {actual}")
    count = (payload.get("torch") or {}).get("device_count", 0)
    if count < args.require_gpus:
        raise SystemExit(f"Need {args.require_gpus} visible GPU(s), found {count}")
    output = args.output or root / "doctor.json"
    write_json(output, payload)
    print(f"Wrote {output}")
    print(f"Free disk: {human_bytes(payload['disk']['free'])}; visible GPUs: {count}")


if __name__ == "__main__":
    main()

