from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from common import git_head, load_config, run_checked, runtime_root


def prepare(destination: Path) -> None:
    cfg = load_config()["upstream"]
    expected = cfg["commit"]
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--filter=blob:none", cfg["repository"], str(destination)],
            check=True,
        )
    if not (destination / ".git").is_dir():
        raise SystemExit(f"Refusing to overwrite non-git path: {destination}")
    run_checked(["git", "fetch", "origin", expected, "--depth=1"], cwd=destination)
    run_checked(["git", "checkout", "--detach", expected], cwd=destination)
    actual = git_head(destination)
    if actual != expected:
        raise SystemExit(f"Upstream pin mismatch: expected {expected}, got {actual}")
    print(f"Pinned SADL upstream: {actual}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clone and pin the official SADL repository.")
    parser.add_argument("--root", help="Runtime root; defaults to JEPA_AUDIT_ROOT")
    args = parser.parse_args()
    root = runtime_root(args.root)
    prepare(root / "upstream" / "SADL")


if __name__ == "__main__":
    main()

