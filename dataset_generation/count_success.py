#!/usr/bin/env python3
"""Count successful episodes in a MiniVLA dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple


def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def count_success(dataset_root: Path) -> Tuple[int, int]:
    episodes_root = dataset_root / "episodes"
    if not episodes_root.exists():
        raise FileNotFoundError(f"episodes directory not found: {episodes_root}")

    total = 0
    success = 0
    for ep_dir in sorted(episodes_root.glob("ep_*")):
        if not ep_dir.is_dir():
            continue

        meta_path = ep_dir / "meta.json"
        if not meta_path.exists():
            continue

        meta = load_json(meta_path)
        total += 1
        if bool(meta.get("rollout", {}).get("success", False)):
            success += 1

    return total, success


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset-root",
        type=str,
        default="data/v0",
        help="Path to dataset root (default: data/v0)",
    )
    args = ap.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    total, success = count_success(dataset_root)

    rate = (success / total) if total else 0.0
    print(f"Dataset root: {dataset_root}")
    print(f"Total episodes: {total}")
    print(f"Success episodes: {success}")
    print(f"Success rate: {rate:.3f}")


if __name__ == "__main__":
    main()
