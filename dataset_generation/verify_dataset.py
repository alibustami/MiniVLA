#!/usr/bin/env python3
"""Verify MiniVLA dataset v0 integrity and print summary stats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

REQUIRED_SPLITS = [
    "train_id",
    "val_id",
    "test_id",
    "test_ood_lang",
    "test_ood_obj",
]


def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def count_frames(dir_path: Path, suffix: str) -> int:
    return len(list(dir_path.glob(f"*.{suffix}")))


def verify_episode(ep_dir: Path) -> Dict[str, float]:
    meta = load_json(ep_dir / "meta.json")
    acts = np.load(ep_dir / "actions_continuous.npy")
    toks = np.load(ep_dir / "actions_tokens.npy")
    poses = np.load(ep_dir / "poses.npy")

    t = acts.shape[0]
    if acts.ndim != 2 or acts.shape[1] != 2:
        raise ValueError(f"{ep_dir.name}: bad actions_continuous shape {acts.shape}")
    if toks.ndim != 2 or toks.shape[1] != 2:
        raise ValueError(f"{ep_dir.name}: bad actions_tokens shape {toks.shape}")
    if poses.ndim != 2 or poses.shape[1] != 7:
        raise ValueError(f"{ep_dir.name}: bad poses shape {poses.shape}")

    if toks.shape[0] != t or poses.shape[0] != t:
        raise ValueError(f"{ep_dir.name}: modality T mismatch")

    rgb_t = count_frames(ep_dir / "rgb_front", "png")
    dep_t = count_frames(ep_dir / "depth_front", "npy")
    seg_t = count_frames(ep_dir / "seg_front", "png")
    if not (rgb_t == dep_t == seg_t == t):
        raise ValueError(
            f"{ep_dir.name}: frame count mismatch rgb={rgb_t} depth={dep_t} seg={seg_t} T={t}"
        )

    # action bounds
    v = acts[:, 0]
    w = acts[:, 1]
    if np.any(v < -1e-5) or np.any(v > 1.0 + 1e-5):
        raise ValueError(f"{ep_dir.name}: linear velocity out of range")
    if np.any(w < -1.5 - 1e-5) or np.any(w > 1.5 + 1e-5):
        raise ValueError(f"{ep_dir.name}: angular velocity out of range")

    term = meta.get("rollout", {}).get("terminated_by", "")
    if term not in {"success", "fail_collision", "fail_timeout"}:
        raise ValueError(f"{ep_dir.name}: invalid terminated_by={term}")

    success = bool(meta.get("rollout", {}).get("success", False))
    ne = float(meta.get("rollout", {}).get("final_ne_m", 0.0))
    tl = float(meta.get("rollout", {}).get("trajectory_length_m", 0.0))
    split = str(meta.get("instruction", {}).get("split", "unknown"))
    collisions = int(meta.get("rollout", {}).get("collision_count", 0))

    return {
        "split": split,
        "success": 1.0 if success else 0.0,
        "ne": ne,
        "tl": tl,
        "collisions": float(collisions),
    }


def verify_all(dataset_root: Path) -> None:
    if not (dataset_root / "dataset_meta.json").exists():
        raise FileNotFoundError("dataset_meta.json missing")

    for split in REQUIRED_SPLITS:
        p = dataset_root / "splits" / f"{split}.txt"
        if not p.exists():
            raise FileNotFoundError(f"missing split file: {p}")

    episodes_root = dataset_root / "episodes"
    ep_dirs = sorted([p for p in episodes_root.glob("ep_*") if p.is_dir()])
    if not ep_dirs:
        raise RuntimeError("no episodes found")

    stats: List[Dict[str, float]] = []
    for ep in ep_dirs:
        stats.append(verify_episode(ep))

    by_split: Dict[str, List[Dict[str, float]]] = {}
    for row in stats:
        by_split.setdefault(row["split"], []).append(row)

    print(f"Verified episodes: {len(stats)}")
    for split, rows in sorted(by_split.items()):
        sr = np.mean([r["success"] for r in rows])
        ne = np.mean([r["ne"] for r in rows])
        tl = np.mean([r["tl"] for r in rows])
        cr = np.mean([1.0 if r["collisions"] > 0 else 0.0 for r in rows])
        print(
            f"- {split:14s} n={len(rows):4d} "
            f"SR={sr:.3f} NE={ne:.3f} TL={tl:.3f} CR={cr:.3f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=str, required=True)
    args = ap.parse_args()
    verify_all(Path(args.dataset_root).resolve())


if __name__ == "__main__":
    main()
