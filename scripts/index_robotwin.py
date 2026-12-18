from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intent_jepa.data import build_index, spatial_split  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Index RoboTwin HDF5 episodes and preview the spatial OOD split.")
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runtime/robotwin-handover-index.json"))
    parser.add_argument("--train-episodes", type=int, default=12)
    args = parser.parse_args()
    records = build_index(args.data_root, args.output)
    train, test = spatial_split(records, args.train_episodes)
    print(f"indexed={len(records)} train={train} held_out={test}")
    for index in train:
        record = records[index]
        print(f"train {index:02d}: centroid=({record.centroid_x:.3f},{record.centroid_y:.3f}) frames={record.frames}")


if __name__ == "__main__":
    main()
