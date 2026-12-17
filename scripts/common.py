from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "artifacts.json"


def load_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def runtime_root(value: str | None = None) -> Path:
    raw = value or os.environ.get("JEPA_AUDIT_ROOT")
    return Path(raw or (PROJECT_ROOT / "runtime")).expanduser().resolve()


def run_checked(command: list[str], *, cwd: Path | None = None) -> str:
    completed = subprocess.run(
        command,
        cwd=cwd,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return completed.stdout.strip()


def git_head(repository: Path) -> str | None:
    try:
        return run_checked(["git", "rev-parse", "HEAD"], cwd=repository)
    except (OSError, subprocess.CalledProcessError):
        return None


def human_bytes(value: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    amount = float(value)
    for unit in units:
        if amount < 1024 or unit == units[-1]:
            return f"{amount:.2f} {unit}"
        amount /= 1024
    raise AssertionError("unreachable")


def write_json(path: Path, payload: Any) -> None:
    def encode(value: Any) -> str:
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            default=encode,
        )
        + "\n",
        encoding="utf-8",
    )


def python_command() -> str:
    return sys.executable

