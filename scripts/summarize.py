from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a compact Markdown report for an evaluation run.")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    environment = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    arguments = run["arguments"]
    expected_path = Path(__file__).resolve().parents[1] / "config" / "reported_results.json"
    expected_cfg = json.loads(expected_path.read_text(encoding="utf-8"))
    key = "/".join(
        (
            arguments["model"],
            arguments["training"],
            f"seed{arguments['checkpoint_seed']}",
            arguments["task"],
            arguments["planner"],
        )
    )
    expected = expected_cfg["checkpoints"].get(key) if run["kind"] == "checkpoint-verification" else None
    actual = float(result["success_rate"])
    rows = [
        "# Evaluation report",
        "",
        f"- Evidence type: `{run['kind']}`",
        f"- Protocol label: `{run['label']}`",
        f"- Task / planner: `{arguments['task']}` / `{arguments['planner']}`",
        f"- Seeds: `{arguments['seeds']}`; episodes per seed: `{arguments['episodes']}`",
        f"- Observed success rate: **{actual:.2f}%**",
    ]
    if expected is not None:
        rows.extend(
            (
                f"- Upstream reported value for this checkpoint: **{expected:.2f}%**",
                f"- Difference: **{actual - expected:+.2f} percentage points**",
            )
        )
    torch_info = environment.get("torch") or {}
    device_names = [device["name"] for device in torch_info.get("devices", [])]
    rows.extend(
        (
            f"- Upstream commit: `{run['upstream_commit']}`",
            f"- Hugging Face revision: `{run['huggingface_revision']}`",
            f"- PyTorch / CUDA: `{torch_info.get('version')}` / `{torch_info.get('cuda_version')}`",
            f"- Visible GPU(s): `{device_names}`",
            "",
            "> A smoke run is an installation check, not a paper-level reproduction. "
            "Author-provided weights test evaluation reproducibility, not training reproducibility.",
            "",
        )
    )
    target = run_dir / "REPORT.md"
    target.write_text("\n".join(rows), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()

