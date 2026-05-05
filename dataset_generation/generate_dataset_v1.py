#!/usr/bin/env python3
"""Generate MiniVLA-Nav dataset v1 in Isaac Sim.

Key improvements over v0:
  - 4 scenes: office, hospital, full_warehouse, warehouse_multiple_shelves
  - 2000 total episodes (700 / 500 / 500 / 300 per scene)
  - Tiered spawn distance: near 1.5-3.5m (30%) / mid 3.5-7m (40%) / far global-pts (30%)
  - success_radius_m = 1.0  (tighter than v0's 1.5m)
  - max_steps = 1000         (from 600 in v0)
  - Extended category inference: shelf, rack, barrel, crate
  - Extended templates: 18 train + 12 OOD  (from 12 + 8 in v0)
  - Per-scene seen/heldout category configuration
  - meta.json includes scene_rel and spawn_tier

Usage:
  /home/ali/isaacsim/python.sh dataset_generation/generate_dataset_v1.py \\
      --output-root data/v1 --seed 42 --headless 1
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import yaml
from PIL import Image


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Scene schedule  (order = generation order; episodes are globally numbered)
# ---------------------------------------------------------------------------
SCENE_SCHEDULE: List[Dict] = [
    {
        "scene_rel": "Isaac/Environments/Office/office.usd",
        "episodes": 700,
        "seen_categories": ["chair", "sofa", "table", "monitor", "plant", "trash_can"],
        "heldout_categories": ["fire_extinguisher", "whiteboard"],
    },
    {
        "scene_rel": "Isaac/Environments/Hospital/hospital.usd",
        "episodes": 500,
        "seen_categories": ["chair", "trash_can"],
        "heldout_categories": ["fire_extinguisher", "whiteboard"],
    },
    {
        "scene_rel": "Isaac/Environments/Simple_Warehouse/full_warehouse.usd",
        "episodes": 500,
        "seen_categories": ["shelf", "rack"],
        "heldout_categories": ["barrel"],
    },
    {
        "scene_rel": "Isaac/Environments/Simple_Warehouse/warehouse_multiple_shelves.usd",
        "episodes": 300,
        "seen_categories": ["shelf", "rack"],
        "heldout_categories": ["barrel"],
    },
]

TOTAL_EPISODES: int = sum(s["episodes"] for s in SCENE_SCHEDULE)  # 2000

SPLIT_RATIOS: Dict[str, float] = {
    "train_id":      0.60,
    "val_id":        0.10,
    "test_id":       0.10,
    "test_ood_lang": 0.10,
    "test_ood_obj":  0.10,
}

# ---------------------------------------------------------------------------
# Language templates  (18 train + 12 OOD; v0 had 12 + 8)
# ---------------------------------------------------------------------------
TRAIN_TEMPLATES: List[str] = [
    # --- original v0 set ---
    "Go to the {object}.",
    "Drive to the {object} and stop.",
    "Approach the {object}.",
    "Move toward the {object}.",
    "Navigate to the {object}.",
    "Go to the {color} {object}.",
    "Drive to the {color} {object} and stop.",
    "Approach the {color} {object}.",
    "Head to the {object}.",
    "Move to the {object} and halt.",
    "Go to the {object} in front of you.",
    "Drive toward the {object} until you reach it.",
    # --- v1 additions ---
    "Get to the {object}.",
    "Your destination is the {object}.",
    "Locate the {object} and stop in front of it.",
    "Go over to the {color} {object}.",
    "Move all the way to the {object}.",
    "Stop next to the {object}.",
]

OOD_TEMPLATES: List[str] = [
    # --- original v0 set ---
    "Make your way to the {object}.",
    "Proceed to the {object}.",
    "Find the {object} and come to a stop.",
    "Roll over to the {color} {object}.",
    "Go straight to the {object}.",
    "Close in on the {object}.",
    "Reach the {object} and stop there.",
    "Move until you're beside the {object}.",
    # --- v1 additions ---
    "Find your way to the {object}.",
    "Head toward the {color} {object} and stop.",
    "Get closer to the {object}.",
    "Park next to the {object}.",
]

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class V1Config:
    robot_rel: str = "Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd"
    robot_prim_path: str = "/World/nova_carter"
    camera_rel: str = "chassis_link/sensors/front_hawk/right/camera_right"

    resolution: Tuple[int, int] = (640, 640)
    max_steps: int = 1000
    success_radius_m: float = 1.0

    v_bounds: Tuple[float, float] = (0.0, 1.0)
    w_bounds: Tuple[float, float] = (-1.5, 1.5)
    v_bins: int = 7
    w_bins: int = 7

    stop_v_eps: float = 0.05
    stop_w_eps: float = 0.10
    stop_hold_steps: int = 5

    avoid_depth_m: float = 0.25
    search_w: float = 0.55
    kp_omega: float = 1.4
    kp_v: float = 0.7
    min_visible_target_pixels: int = 32
    collision_stall_steps: int = 16
    collision_min_cmd_v: float = 0.12
    collision_min_progress_m: float = 0.003
    collision_displacement_threshold_m: float = 0.10

    # Spawn tier weights (near / mid / far).  Must sum to 1.
    spawn_tier_weights: Tuple[float, float, float] = (0.30, 0.40, 0.30)
    spawn_near_radius: Tuple[float, float] = (1.5, 3.5)
    spawn_mid_radius:  Tuple[float, float] = (3.5, 7.0)
    # far tier uses global scene spawn points loaded from spawn_points_<scene>.yaml


SPAWN_DISPLACEMENT_THRESHOLD: float = 0.08
MAX_SPAWN_RETRIES: int = 8
MAX_CONSECUTIVE_FAILURES: int = 50


# ---------------------------------------------------------------------------
# Pure utilities  (unchanged from v0)
# ---------------------------------------------------------------------------
def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def quat_to_yaw(qw: float, qx: float, qy: float, qz: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap_pi(x: float) -> float:
    while x > math.pi:
        x -= 2.0 * math.pi
    while x < -math.pi:
        x += 2.0 * math.pi
    return x


def discretize_action(
    v: float,
    w: float,
    v_bounds: Tuple[float, float],
    w_bounds: Tuple[float, float],
    v_bins: int,
    w_bins: int,
) -> Tuple[int, int]:
    v_edges = np.linspace(v_bounds[0], v_bounds[1], v_bins)
    w_edges = np.linspace(w_bounds[0], w_bounds[1], w_bins)
    return int(np.argmin(np.abs(v_edges - v))), int(np.argmin(np.abs(w_edges - w)))


def save_yaml(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def load_yaml(path: Path) -> object:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_split_files(dataset_root: Path, split_map: Dict[str, List[str]]) -> None:
    split_dir = dataset_root / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for split_name, ep_ids in split_map.items():
        with (split_dir / f"{split_name}.txt").open("w", encoding="utf-8") as f:
            for ep_id in ep_ids:
                f.write(f"{ep_id}\n")


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------
class DatasetGeneratorV1:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.cfg = V1Config(max_steps=args.max_steps)
        self.rng = random.Random(args.seed)
        self.dataset_root = Path(args.output_root).resolve()
        self.episodes_root = self.dataset_root / "episodes"
        self.dataset_root.mkdir(parents=True, exist_ok=True)
        self.episodes_root.mkdir(parents=True, exist_ok=True)

        sp_dir = getattr(args, "spawn_points_dir", None)
        self._spawn_points_dir: Optional[Path] = Path(sp_dir).resolve() if sp_dir else None

        self._scene_catalogs: Dict[str, Dict] = {}
        self._validated_scenes: Set[str] = set()
        self._physics_dt: Optional[float] = None
        self._isaac_sim_version = self._lookup_isaac_sim_version()
        self._generator_git_commit = self._lookup_git_commit_hash()

    # ------------------------------------------------------------------
    # Versioning helpers
    # ------------------------------------------------------------------
    def _lookup_isaac_sim_version(self) -> Optional[str]:
        for p in Path(__file__).resolve().parents:
            v = p / "VERSION"
            if v.exists():
                return v.read_text(encoding="utf-8").strip()
        return None

    def _lookup_git_commit_hash(self) -> Optional[str]:
        repo_root = Path(__file__).resolve().parents[1]
        try:
            return subprocess.check_output(
                ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip() or None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Category inference  (extended from v0 — adds warehouse objects)
    # ------------------------------------------------------------------
    def _infer_category_from_name(self, prim_name: str) -> Optional[str]:
        name = prim_name.lower()
        tokens = re.findall(r"[a-z]+", name)
        if any(t.startswith("chair") for t in tokens):
            return "chair"
        if any(t in ("sofa", "couch", "armchair") for t in tokens):
            return "sofa"
        if any(t.startswith("table") and not t.startswith("tablet") for t in tokens):
            return "table"
        if any(t.startswith("monitor") or t.startswith("tv") or t.startswith("display") for t in tokens):
            return "monitor"
        if any(t.startswith("plant") for t in tokens):
            return "plant"
        if any(t in ("trashcan", "trash") for t in tokens):
            return "trash_can"
        if any(t.startswith("extinguisher") for t in tokens):
            return "fire_extinguisher"
        if any(t.startswith("whiteboard") for t in tokens):
            return "whiteboard"
        # Warehouse categories (v1 additions)
        if any(t in ("shelf", "shelve") for t in tokens):
            return "shelf"
        if any(
            t in ("rack", "rackframe", "rackshelf", "rackshield", "rackpile")
            for t in tokens
        ):
            return "rack"
        if any(t.startswith("barrel") for t in tokens):
            return "barrel"
        if any(t in ("crate", "crateplastic") for t in tokens):
            return "crate"
        return None

    def _discover_targets_from_stage(self, stage: object) -> List[Dict]:
        targets: List[Dict] = []
        default_prim = stage.GetDefaultPrim()
        root_path = str(default_prim.GetPath()) if default_prim else "/Root"
        seen_paths: set = set()
        category_counts: Dict[str, int] = {}

        for prim in stage.Traverse():
            pp = str(prim.GetPath())
            if not pp.startswith(root_path + "/"):
                continue
            if pp.count("/") != root_path.count("/") + 1:
                continue
            cat = self._infer_category_from_name(prim.GetName())
            if cat is None or pp in seen_paths:
                continue
            seen_paths.add(pp)
            category_counts[cat] = category_counts.get(cat, 0) + 1
            targets.append(
                {
                    "id": f"{cat}_{category_counts[cat]:03d}",
                    "category": cat,
                    "color": "unknown",
                    "prim_path": pp,
                }
            )

        targets.sort(key=lambda t: str(t["prim_path"]))
        return targets

    # ------------------------------------------------------------------
    # Per-scene catalog management
    # ------------------------------------------------------------------
    def _find_spawn_points_path(self, scene_stem: str) -> Optional[Path]:
        # 1. output dir (data/v1/)
        p = self.dataset_root / f"spawn_points_{scene_stem}.yaml"
        if p.exists():
            return p
        # 2. explicit --spawn-points-dir
        if self._spawn_points_dir:
            p2 = self._spawn_points_dir / f"spawn_points_{scene_stem}.yaml"
            if p2.exists():
                return p2
        # 3. auto-detect sibling v0 directory
        p3 = self.dataset_root.parent / "v0" / f"spawn_points_{scene_stem}.yaml"
        if p3.exists():
            return p3
        return None

    def _load_scene_catalog(self, scene_cfg: Dict) -> Dict:
        scene_rel = scene_cfg["scene_rel"]
        if scene_rel in self._scene_catalogs:
            return self._scene_catalogs[scene_rel]

        scene_stem = Path(scene_rel).stem.lower().replace(" ", "_")
        targets_path = self.dataset_root / f"targets_{scene_stem}.yaml"

        if targets_path.exists():
            catalog = load_yaml(targets_path)
            catalog = catalog if isinstance(catalog, dict) else {}
        else:
            catalog = {}

        catalog.setdefault("targets", [])
        catalog["seen_categories"] = list(scene_cfg["seen_categories"])
        catalog["heldout_categories"] = list(scene_cfg["heldout_categories"])

        sp_path = self._find_spawn_points_path(scene_stem)
        if sp_path:
            try:
                sp_data = load_yaml(sp_path)
                pts = (
                    sp_data.get("spawn_points", [])
                    if isinstance(sp_data, dict)
                    else sp_data if isinstance(sp_data, list) else []
                )
                if pts:
                    catalog["spawn_points"] = pts
                    print(f"[spawn] Loaded {len(pts)} spawn points from {sp_path}")
            except Exception as exc:
                print(f"[spawn] Warning: could not load {sp_path}: {exc}")
        else:
            print(
                f"[spawn] No spawn_points_{scene_stem}.yaml found — "
                "far-tier will fall back to mid-tier radius"
            )

        self._scene_catalogs[scene_rel] = catalog
        return catalog

    def _validate_scene_catalog(
        self, stage: object, catalog: Dict, scene_cfg: Dict
    ) -> Dict:
        scene_rel = scene_cfg["scene_rel"]
        scene_stem = Path(scene_rel).stem.lower().replace(" ", "_")

        raw = catalog.get("targets", [])
        valid = [
            t
            for t in raw
            if isinstance(t, dict)
            and stage.GetPrimAtPath(str(t.get("prim_path", ""))).IsValid()
        ]

        discovered = self._discover_targets_from_stage(stage)
        merged = {str(t["prim_path"]): t for t in valid}
        for t in discovered:
            merged.setdefault(str(t["prim_path"]), t)
        catalog["targets"] = list(merged.values())

        if not catalog["targets"]:
            raise RuntimeError(
                f"No navigable targets found in {scene_rel}. "
                "Check _infer_category_from_name for the prim naming in this scene."
            )

        save_yaml(self.dataset_root / f"targets_{scene_stem}.yaml", catalog)

        cat_summary = ", ".join(
            f"{cat}:{sum(1 for t in catalog['targets'] if t.get('category') == cat)}"
            for cat in sorted({t.get("category", "") for t in catalog["targets"]})
        )
        print(f"[catalog] {scene_stem}: {len(catalog['targets'])} targets — {cat_summary}")

        self._scene_catalogs[scene_rel] = catalog
        self._validated_scenes.add(scene_rel)
        return catalog

    # ------------------------------------------------------------------
    # Episode plan per scene
    # ------------------------------------------------------------------
    def _build_scene_plan(self, scene_episodes: int) -> List[Dict[str, str]]:
        splits: Dict[str, int] = {
            s: int(round(scene_episodes * r)) for s, r in SPLIT_RATIOS.items()
        }
        # Correct rounding drift against train_id.
        diff = sum(splits.values()) - scene_episodes
        splits["train_id"] -= diff

        plan: List[Dict[str, str]] = [
            {"split": s} for s, n in splits.items() for _ in range(n)
        ]
        self.rng.shuffle(plan)
        return plan

    # ------------------------------------------------------------------
    # Target / instruction selection
    # ------------------------------------------------------------------
    def _choose_target(self, catalog: Dict, split: str) -> Dict:
        targets = catalog["targets"]
        held = set(catalog.get("heldout_categories", []))
        pool = (
            [t for t in targets if t.get("category") in held]
            if split == "test_ood_obj"
            else [t for t in targets if t.get("category") not in held]
        )
        if not pool:
            pool = targets

        by_cat: Dict[str, List[Dict]] = {}
        for t in pool:
            by_cat.setdefault(str(t.get("category", "object")), []).append(t)
        cat = self.rng.choice(sorted(by_cat.keys()))
        return self.rng.choice(by_cat[cat])

    def _target_world_position(self, stage: object, target_prim: str) -> np.ndarray:
        xyz = np.zeros(3, dtype=np.float32)
        prim = stage.GetPrimAtPath(target_prim)
        if not prim.IsValid():
            return xyz
        try:
            from pxr import Usd, UsdGeom
            bc = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=True
            )
            r = bc.ComputeWorldBound(prim).ComputeAlignedRange()
            xyz = np.array(
                [
                    0.5 * (r.GetMin()[0] + r.GetMax()[0]),
                    0.5 * (r.GetMin()[1] + r.GetMax()[1]),
                    0.5 * (r.GetMin()[2] + r.GetMax()[2]),
                ],
                dtype=np.float32,
            )
        except Exception:
            pass
        return xyz

    def _choose_instruction(self, split: str, target: Dict) -> Dict[str, str]:
        color = str(target.get("color", "unknown"))
        has_color = color not in ("unknown", "", "none")

        if split == "test_ood_lang":
            raw = OOD_TEMPLATES
            prefix = "ood"
        else:
            raw = TRAIN_TEMPLATES
            prefix = "train"

        # Exclude {color} templates when target has no known color.
        pool = [
            {"id": f"{prefix}_{i+1:02d}", "text": t}
            for i, t in enumerate(raw)
            if "{color}" not in t or has_color
        ]
        if not pool:
            pool = [{"id": f"{prefix}_01", "text": raw[0]}]

        tmpl = self.rng.choice(pool)
        obj = str(target.get("category", "object")).replace("_", " ")
        text = tmpl["text"].format(object=obj, color=color).replace("  ", " ").strip()
        return {"template_id": tmpl["id"], "text": text}

    # ------------------------------------------------------------------
    # Tiered spawn selection
    # ------------------------------------------------------------------
    def _pick_spawn_tier(self) -> str:
        w = self.cfg.spawn_tier_weights
        r = self.rng.random()
        if r < w[0]:
            return "near"
        if r < w[0] + w[1]:
            return "mid"
        return "far"

    def _select_spawn(
        self,
        catalog: Dict,
        target_xyz: Optional[np.ndarray],
        tier: str,
    ) -> Dict:
        global_pts = catalog.get("spawn_points", [])

        if tier == "far" and global_pts:
            sp = dict(self.rng.choice(global_pts))
            sp["yaw_deg"] = self.rng.uniform(-180.0, 180.0)
            return sp

        # near / mid (or far fallback when no global points available)
        lo, hi = (
            self.cfg.spawn_near_radius if tier == "near" else self.cfg.spawn_mid_radius
        )

        if target_xyz is not None:
            radius = self.rng.uniform(lo, hi)
            theta = self.rng.uniform(-math.pi, math.pi)
            sx = float(target_xyz[0] + radius * math.cos(theta))
            sy = float(target_xyz[1] + radius * math.sin(theta))
            yaw = math.degrees(
                math.atan2(float(target_xyz[1] - sy), float(target_xyz[0] - sx))
            )
            yaw += self.rng.uniform(-25.0, 25.0)
            return {"xyz": [sx, sy, 0.0], "yaw_deg": yaw}

        if global_pts:
            sp = dict(self.rng.choice(global_pts))
            sp["yaw_deg"] = self.rng.uniform(-180.0, 180.0)
            return sp

        return {"xyz": [0.0, 0.0, 0.0], "yaw_deg": 0.0}

    # ------------------------------------------------------------------
    # Resume helpers
    # ------------------------------------------------------------------
    def _scan_existing_episodes(
        self,
    ) -> Tuple[int, Dict[str, int], Dict[str, List[str]], List[Dict]]:
        """Scan episodes/ and return (total_done, scene_done, split_map, summary_rows)."""
        total_done = 0
        scene_done: Dict[str, int] = {}
        split_to_ep_ids: Dict[str, List[str]] = {s: [] for s in SPLIT_RATIOS}
        summary: List[Dict] = []

        if not self.episodes_root.exists():
            return 0, scene_done, split_to_ep_ids, summary

        for ep_dir in sorted(self.episodes_root.iterdir()):
            meta_path = ep_dir / "meta.json"
            if not meta_path.exists():
                continue
            try:
                with meta_path.open(encoding="utf-8") as f:
                    m = json.load(f)
                scene_rel = m.get("scene_rel", "")
                if scene_rel:
                    scene_done[scene_rel] = scene_done.get(scene_rel, 0) + 1
                split = m.get("instruction", {}).get("split", "train_id")
                ep_id = m.get("episode_id", ep_dir.name)
                split_to_ep_ids.setdefault(split, []).append(ep_id)
                summary.append(
                    {
                        "episode_id": ep_id,
                        "scene_rel": scene_rel,
                        "split": split,
                        "spawn_tier": m.get("spawn", {}).get("tier", "unknown"),
                        "spawn_to_target_dist_m": m.get("spawn", {}).get(
                            "spawn_to_target_dist_m", 0.0
                        ),
                        "final_ne_m": m["rollout"]["final_ne_m"],
                        "trajectory_length_m": m["rollout"]["trajectory_length_m"],
                        "num_steps": m["rollout"]["num_steps"],
                    }
                )
                total_done += 1
            except Exception as exc:
                print(f"[resume] Warning: could not read {meta_path}: {exc}")

        return total_done, scene_done, split_to_ep_ids, summary

    # ------------------------------------------------------------------
    # Main generation loop
    # ------------------------------------------------------------------
    def generate(self) -> None:  # noqa: C901
        from isaacsim import SimulationApp

        simulation_app = SimulationApp({"headless": bool(self.args.headless)})

        import carb
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation
        from isaacsim.core.utils.stage import (
            add_reference_to_stage,
            get_current_stage,
            is_stage_loading,
            open_stage,
        )
        from isaacsim.sensors.camera import Camera
        from isaacsim.storage.native import get_assets_root_path

        assets_root = Path(get_assets_root_path())
        robot_path = assets_root / self.cfg.robot_rel
        if not robot_path.exists():
            raise FileNotFoundError(f"Missing robot USD: {robot_path}")

        # ---- resume or fresh start ----
        if getattr(self.args, "resume", False):
            global_success_count, scene_done, split_to_ep_ids, all_summary = (
                self._scan_existing_episodes()
            )
            print(f"\n[resume] Resuming from episode {global_success_count + 1}")
            for sc_rel, cnt in scene_done.items():
                budget = next(
                    (s["episodes"] for s in SCENE_SCHEDULE if s["scene_rel"] == sc_rel),
                    "?",
                )
                print(f"[resume]   {Path(sc_rel).stem}: {cnt}/{budget} done")
        else:
            global_success_count = 0
            split_to_ep_ids = {s: [] for s in SPLIT_RATIOS}
            all_summary = []
            scene_done = {}

        try:
            for scene_cfg in SCENE_SCHEDULE:
                scene_rel = scene_cfg["scene_rel"]
                scene_path = assets_root / scene_rel
                scene_stem = Path(scene_rel).stem.lower().replace(" ", "_")
                scene_budget = scene_cfg["episodes"]

                already_done = scene_done.get(scene_rel, 0)
                remaining = scene_budget - already_done

                if not scene_path.exists():
                    print(f"[generator] Scene USD not found, skipping: {scene_path}")
                    continue

                if remaining <= 0:
                    print(
                        f"[generator] Scene {scene_stem} already complete "
                        f"({already_done}/{scene_budget}), skipping."
                    )
                    continue

                print(f"\n{'='*60}")
                print(f"[generator] Scene : {scene_stem}")
                print(f"[generator] Budget: {remaining} remaining  ({already_done}/{scene_budget} done)")
                print(f"{'='*60}")

                catalog = self._load_scene_catalog(scene_cfg)
                scene_plan = self._build_scene_plan(remaining)

                success_count = 0
                attempt_count = 0
                consecutive_failures = 0
                catalog_validated = scene_rel in self._validated_scenes

                while success_count < remaining:
                    attempt_count += 1
                    ep_id = f"ep_{global_success_count + 1:06d}"
                    split = scene_plan[success_count]["split"]

                    # ---- reset world ----
                    if World.instance():
                        World.instance().clear_instance()
                    if not open_stage(str(scene_path)):
                        raise RuntimeError(f"Failed to open stage: {scene_path}")
                    while is_stage_loading():
                        simulation_app.update()

                    stage = get_current_stage()

                    try:
                        from pxr import UsdGeom as _UsdGeom
                        meters_per_unit = float(_UsdGeom.GetStageMetersPerUnit(stage))
                        if meters_per_unit <= 0.0:
                            meters_per_unit = 1.0
                    except Exception:
                        meters_per_unit = 1.0

                    if not catalog_validated:
                        catalog = self._validate_scene_catalog(stage, catalog, scene_cfg)
                        catalog_validated = True

                    target = self._choose_target(catalog, split)
                    instr = self._choose_instruction(split, target)
                    target_prim = str(target.get("prim_path"))
                    target_xyz = self._target_world_position(stage, target_prim)

                    # ---- spawn tier ----
                    spawn_tier = self._pick_spawn_tier()
                    _spawn_candidate = self._select_spawn(catalog, target_xyz, spawn_tier)

                    # ---- build world + robot ----
                    world = World(stage_units_in_meters=1.0)
                    add_reference_to_stage(
                        usd_path=str(robot_path), prim_path=self.cfg.robot_prim_path
                    )
                    robot = world.scene.add(
                        Articulation(
                            prim_paths_expr=self.cfg.robot_prim_path, name="nova_carter"
                        )
                    )
                    world.reset()

                    if self._physics_dt is None:
                        try:
                            self._physics_dt = float(world.get_physics_dt())
                        except Exception:
                            pass

                    # ---- camera ----
                    camera_prim_path = (
                        f"{self.cfg.robot_prim_path}/{self.cfg.camera_rel}"
                    )
                    if not stage.GetPrimAtPath(camera_prim_path).IsValid():
                        raise ValueError(f"Camera prim not found: {camera_prim_path}")

                    camera = Camera(
                        prim_path=camera_prim_path,
                        name="front_rgbd",
                        resolution=self.cfg.resolution,
                    )
                    w_res, h_res = self.cfg.resolution
                    for _cp in (stage.GetPrimAtPath(camera_prim_path), None):
                        try:
                            if _cp is not None:
                                h_ap = float(_cp.GetAttribute("horizontalAperture").Get())
                            else:
                                h_ap = float(camera.get_horizontal_aperture())
                            if h_ap > 0.0:
                                v_ap = h_ap * h_res / w_res
                                if _cp is not None:
                                    _cp.GetAttribute("verticalAperture").Set(v_ap)
                                else:
                                    camera.set_vertical_aperture(v_ap)
                        except Exception:
                            pass
                    camera.initialize()
                    camera.add_distance_to_image_plane_to_frame()
                    camera.add_instance_id_segmentation_to_frame()

                    # ---- episode directories ----
                    ep_dir = self.episodes_root / ep_id
                    if ep_dir.exists():
                        shutil.rmtree(ep_dir, ignore_errors=True)
                    for sub in ("rgb_front", "depth_front", "seg_front"):
                        (ep_dir / sub).mkdir(parents=True, exist_ok=True)

                    actions: List[np.ndarray] = []
                    action_tokens: List[np.ndarray] = []
                    poses: List[np.ndarray] = []

                    stopped_count = 0
                    stalled_steps = 0
                    collision_count = 0
                    collision_first_step: Optional[int] = None
                    terminated_by = "fail_timeout"
                    success = False
                    prev_xy: Optional[np.ndarray] = None
                    prev_cmd_v = 0.0
                    target_instance_ids: Optional[np.ndarray] = None

                    wheel_names = ["joint_wheel_left", "joint_wheel_right"]
                    wheel_idx = [int(robot.get_dof_index(n)) for n in wheel_names]

                    # ---- spawn validation ----
                    spawn_valid = False
                    for _try in range(MAX_SPAWN_RETRIES):
                        if _try > 0:
                            _spawn_candidate = self._select_spawn(
                                catalog, target_xyz, spawn_tier
                            )
                        spawn = _spawn_candidate
                        intended_xyz = np.asarray(spawn["xyz"], dtype=np.float32)
                        yaw_s = math.radians(float(spawn.get("yaw_deg", 0.0)))
                        q_sp = np.array(
                            [[math.cos(yaw_s / 2), 0.0, 0.0, math.sin(yaw_s / 2)]],
                            dtype=np.float32,
                        )
                        robot.set_world_poses(
                            positions=intended_xyz.reshape(1, 3), orientations=q_sp
                        )
                        world.play()
                        for _ in range(3):
                            world.step(render=True)
                        actual_pos, _ = robot.get_world_poses()
                        disp = float(
                            np.linalg.norm(actual_pos[0, :2] - intended_xyz[:2])
                        )
                        if disp < SPAWN_DISPLACEMENT_THRESHOLD:
                            spawn_valid = True
                            break
                        carb.log_warn(
                            f"[spawn] Attempt {_try+1}/{MAX_SPAWN_RETRIES}: "
                            f"disp={disp:.3f}m — retrying"
                        )
                        world.pause()

                    spawn_dist_m = float(
                        np.linalg.norm(
                            (np.asarray(spawn["xyz"][:2]) - target_xyz[:2])
                            * meters_per_unit
                        )
                    )

                    if not spawn_valid:
                        shutil.rmtree(ep_dir, ignore_errors=True)
                        consecutive_failures += 1
                        sr = 100.0 * success_count / max(attempt_count, 1)
                        print(
                            f"[attempt {attempt_count}] {ep_id} scene={scene_stem} "
                            f"terminated_by=bad_spawn | SR={sr:.1f}%"
                        )
                        if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                            print(
                                f"[generator] {MAX_CONSECUTIVE_FAILURES} consecutive "
                                "failures — stopping scene early."
                            )
                            break
                        continue

                    # ---- rollout ----
                    for step in range(self.cfg.max_steps):
                        world.step(render=True)
                        frame = camera.get_current_frame()

                        # RGB
                        rgb_rgba = np.asarray(
                            frame.get(
                                "rgb",
                                np.zeros(
                                    (self.cfg.resolution[1], self.cfg.resolution[0], 4),
                                    dtype=np.uint8,
                                ),
                            )
                        )
                        rgb = (
                            rgb_rgba[:, :, :3].astype(np.uint8, copy=False)
                            if rgb_rgba.ndim == 3 and rgb_rgba.shape[-1] >= 3
                            else np.zeros(
                                (self.cfg.resolution[1], self.cfg.resolution[0], 3),
                                dtype=np.uint8,
                            )
                        )

                        # Depth
                        depth = np.asarray(
                            frame.get(
                                "distance_to_image_plane",
                                np.zeros(
                                    (self.cfg.resolution[1], self.cfg.resolution[0]),
                                    dtype=np.float32,
                                ),
                            ),
                            dtype=np.float32,
                        )
                        if depth.ndim != 2:
                            depth = np.zeros(
                                (self.cfg.resolution[1], self.cfg.resolution[0]),
                                dtype=np.float32,
                            )
                        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)

                        # Segmentation
                        seg_inst = np.zeros(depth.shape, dtype=np.uint32)
                        seg_info: Dict = {}
                        raw_seg = frame.get("instance_id_segmentation", {})
                        if isinstance(raw_seg, dict):
                            if "data" in raw_seg:
                                seg_inst = np.asarray(raw_seg["data"], dtype=np.uint32)
                                if seg_inst.shape != depth.shape:
                                    seg_inst = np.zeros(depth.shape, dtype=np.uint32)
                            seg_info = raw_seg.get("info", {})

                        # Resolve target instance IDs on first successful frame.
                        if target_instance_ids is None or target_instance_ids.size == 0:
                            ids = []
                            id_to_labels = (
                                seg_info.get("idToLabels", {})
                                if isinstance(seg_info, dict)
                                else {}
                            )
                            for key, value in id_to_labels.items():
                                label = str(value)
                                if label == target_prim or label.startswith(
                                    target_prim + "/"
                                ):
                                    try:
                                        ids.append(int(key))
                                    except Exception:
                                        pass
                            target_instance_ids = (
                                np.asarray(sorted(set(ids)), dtype=np.int32)
                                if ids
                                else np.asarray([], dtype=np.int32)
                            )

                        target_mask = (
                            np.isin(seg_inst, target_instance_ids)
                            if target_instance_ids is not None
                            and target_instance_ids.size > 0
                            else np.zeros(depth.shape, dtype=bool)
                        )
                        visible = (
                            int(np.count_nonzero(target_mask))
                            >= self.cfg.min_visible_target_pixels
                        )

                        # Save sensor frames.
                        Image.fromarray(rgb).save(
                            ep_dir / "rgb_front" / f"{step:06d}.png"
                        )
                        np.save(ep_dir / "depth_front" / f"{step:06d}.npy", depth)
                        seg_u16 = np.clip(seg_inst, 0, np.iinfo(np.uint16).max).astype(
                            np.uint16
                        )
                        Image.fromarray(seg_u16).save(
                            ep_dir / "seg_front" / f"{step:06d}.png"
                        )

                        # Robot state.
                        pos, ori = robot.get_world_poses()
                        x, y, z = pos[0]
                        qw, qx, qy, qz = ori[0]
                        poses.append(
                            np.array([x, y, z, qw, qx, qy, qz], dtype=np.float32)
                        )
                        curr_xy = np.array([x, y], dtype=np.float32)

                        gt_vec = (
                            (target_xyz[:2] - curr_xy).astype(np.float64)
                            * meters_per_unit
                        )
                        gt_dist = float(np.linalg.norm(gt_vec))
                        robot_yaw = quat_to_yaw(
                            float(qw), float(qx), float(qy), float(qz)
                        )

                        # Expert controller (identical logic to v0).
                        if visible:
                            ys, xs = np.where(target_mask)
                            cx = float(np.mean(xs))
                            center_x = depth.shape[1] * 0.5
                            ex = (cx - center_x) / max(center_x, 1.0)
                            omega = clamp(
                                -self.cfg.kp_omega * ex, *self.cfg.w_bounds
                            )
                            dvals = depth[target_mask]
                            dvals = dvals[np.isfinite(dvals) & (dvals > 0.05)]
                            dist_obs = (
                                float(np.median(dvals)) if dvals.size else gt_dist
                            )
                            v = clamp(
                                self.cfg.kp_v
                                * (dist_obs - self.cfg.success_radius_m),
                                *self.cfg.v_bounds,
                            )
                        else:
                            desired_yaw = math.atan2(
                                float(gt_vec[1]), float(gt_vec[0])
                            )
                            yaw_err = wrap_pi(desired_yaw - robot_yaw)
                            omega = clamp(
                                self.cfg.kp_omega * yaw_err, *self.cfg.w_bounds
                            )
                            v = clamp(
                                self.cfg.kp_v * gt_dist, *self.cfg.v_bounds
                            )
                            if abs(yaw_err) > 0.45:
                                v = min(v, 0.20)

                        # Obstacle avoidance.
                        h_img, w_img = depth.shape
                        box = depth[
                            int(h_img * 0.55) : int(h_img * 0.95),
                            int(w_img * 0.25) : int(w_img * 0.75),
                        ]
                        finite = box[np.isfinite(box) & (box > 0.05)]
                        near_obstacle = bool(
                            finite.size
                            and float(np.percentile(finite, 5)) < self.cfg.avoid_depth_m
                        )
                        if near_obstacle and not visible:
                            v = min(v, 0.12)
                            omega = (
                                self.cfg.search_w
                                if omega >= 0.0
                                else -self.cfg.search_w
                            )

                        # Zero command when inside success radius.
                        if gt_dist <= self.cfg.success_radius_m:
                            v = 0.0
                            omega = 0.0

                        # Collision detection via stall.
                        if prev_xy is not None:
                            progress = float(np.linalg.norm(curr_xy - prev_xy))
                            if (
                                prev_cmd_v >= self.cfg.collision_min_cmd_v
                                and near_obstacle
                                and progress < self.cfg.collision_min_progress_m
                            ):
                                stalled_steps += 1
                            else:
                                stalled_steps = 0

                        if stalled_steps >= self.cfg.collision_stall_steps:
                            collision_count += 1
                            if collision_first_step is None:
                                collision_first_step = step
                            terminated_by = "fail_collision"
                            v = 0.0
                            omega = 0.0

                        # Stop-hold success check.
                        if (
                            abs(v) < self.cfg.stop_v_eps
                            and abs(omega) < self.cfg.stop_w_eps
                        ):
                            stopped_count += 1
                        else:
                            stopped_count = 0

                        if (
                            gt_dist <= self.cfg.success_radius_m
                            and stopped_count >= self.cfg.stop_hold_steps
                        ):
                            terminated_by = "success"
                            success = True

                        # Apply wheel velocities.
                        wheel_base, wheel_r = 0.52, 0.14
                        w_left = (v - 0.5 * wheel_base * omega) / wheel_r
                        w_right = (v + 0.5 * wheel_base * omega) / wheel_r
                        robot.set_joint_velocities(
                            np.array([[w_left, w_right]], dtype=np.float32),
                            joint_indices=wheel_idx,
                        )

                        actions.append(np.array([v, omega], dtype=np.float32))
                        vb, wb = discretize_action(
                            v,
                            omega,
                            self.cfg.v_bounds,
                            self.cfg.w_bounds,
                            self.cfg.v_bins,
                            self.cfg.w_bins,
                        )
                        action_tokens.append(np.array([vb, wb], dtype=np.int16))

                        prev_xy = curr_xy
                        prev_cmd_v = abs(v)
                        if success or terminated_by == "fail_collision":
                            break

                    # ---- post-rollout ----
                    if not success and collision_count > 0:
                        terminated_by = "fail_collision"
                    elif not success:
                        terminated_by = "fail_timeout"

                    acts = np.asarray(actions, dtype=np.float32).reshape(-1, 2)
                    toks = np.asarray(action_tokens, dtype=np.int16).reshape(-1, 2)
                    p_arr = np.asarray(poses, dtype=np.float32).reshape(-1, 7)

                    final_xy = p_arr[-1, :2] if p_arr.shape[0] else np.zeros(2)
                    ne = (
                        float(np.linalg.norm(final_xy - target_xyz[:2]))
                        * meters_per_unit
                    )
                    tl = (
                        float(
                            np.sum(
                                np.linalg.norm(np.diff(p_arr[:, :2], axis=0), axis=1)
                            )
                        )
                        * meters_per_unit
                        if p_arr.shape[0] > 1
                        else 0.0
                    )
                    sr = 100.0 * (success_count + (1 if success else 0)) / attempt_count

                    if success:
                        np.save(ep_dir / "actions_continuous.npy", acts)
                        np.save(ep_dir / "actions_tokens.npy", toks)
                        np.save(ep_dir / "poses.npy", p_arr)

                        meta = {
                            "dataset_version": "v1.0",
                            "episode_id": ep_id,
                            "scene_id": scene_path.name,
                            "scene_rel": scene_rel,
                            "robot": {
                                "name": "nova_carter",
                                "prim_path": self.cfg.robot_prim_path,
                            },
                            "task": {
                                "type": "language_conditioned_object_approach",
                                "success_radius_m": self.cfg.success_radius_m,
                                "max_steps": self.cfg.max_steps,
                                "collision_mode": "strict",
                                "collision_displacement_threshold_m": self.cfg.collision_displacement_threshold_m,
                                "stop_rule": {
                                    "type": "stop_hold",
                                    "v_eps": self.cfg.stop_v_eps,
                                    "w_eps": self.cfg.stop_w_eps,
                                    "hold_steps": self.cfg.stop_hold_steps,
                                },
                            },
                            "goal": {
                                "target_category": target.get("category"),
                                "target_id": target.get("id"),
                                "target_prim_path": target_prim,
                                "goal_position_xyz_m": target_xyz.tolist(),
                            },
                            "instruction": {
                                "text": instr["text"],
                                "template_id": instr["template_id"],
                                "split": split,
                            },
                            "spawn": {
                                "tier": spawn_tier,
                                "spawn_to_target_dist_m": round(spawn_dist_m, 3),
                            },
                            "rollout": {
                                "num_steps": int(acts.shape[0]),
                                "terminated_by": terminated_by,
                                "success": True,
                                "collision_count": int(collision_count),
                                "collision_first_step": collision_first_step,
                                "final_ne_m": ne,
                                "trajectory_length_m": tl,
                            },
                            "sensors": {
                                "rgb_front": {
                                    "resolution": list(self.cfg.resolution),
                                    "format": "png",
                                },
                                "depth_front": {
                                    "resolution": list(self.cfg.resolution),
                                    "units": "m",
                                    "format": "npy",
                                },
                                "seg_front": {
                                    "resolution": list(self.cfg.resolution),
                                    "type": "instance_id",
                                    "format": "png",
                                },
                            },
                            "created_utc": now_utc(),
                        }
                        with (ep_dir / "meta.json").open("w", encoding="utf-8") as f:
                            json.dump(meta, f, indent=2)

                        split_to_ep_ids.setdefault(split, []).append(ep_id)
                        all_summary.append(
                            {
                                "episode_id": ep_id,
                                "scene_rel": scene_rel,
                                "split": split,
                                "spawn_tier": spawn_tier,
                                "spawn_to_target_dist_m": spawn_dist_m,
                                "final_ne_m": ne,
                                "trajectory_length_m": tl,
                                "num_steps": int(acts.shape[0]),
                            }
                        )
                        print(
                            f"[{global_success_count+1}/{TOTAL_EPISODES}] {ep_id} "
                            f"scene={scene_stem} split={split} tier={spawn_tier} "
                            f"steps={acts.shape[0]} ne={ne:.3f} tl={tl:.2f} "
                            f"(attempt {attempt_count}) | SR={sr:.1f}%"
                        )
                        success_count += 1
                        global_success_count += 1
                        consecutive_failures = 0
                    else:
                        shutil.rmtree(ep_dir, ignore_errors=True)
                        print(
                            f"[attempt {attempt_count}] {ep_id} scene={scene_stem} "
                            f"terminated_by={terminated_by} steps={acts.shape[0]} "
                            f"ne={ne:.3f} (discarded) | SR={sr:.1f}%"
                        )
                        consecutive_failures += 1
                        if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                            print(
                                f"[generator] {MAX_CONSECUTIVE_FAILURES} consecutive "
                                "failures — stopping scene early."
                            )
                            break

            write_split_files(self.dataset_root, split_to_ep_ids)
            self._write_dataset_meta(all_summary)
            print(
                f"\n[generator] Done. {global_success_count} episodes saved to "
                f"{self.dataset_root}"
            )

        finally:
            simulation_app.close(wait_for_replicator=False)

    # ------------------------------------------------------------------
    # Dataset metadata
    # ------------------------------------------------------------------
    def _write_dataset_meta(self, summary: List[Dict]) -> None:
        by_split: Dict[str, List[Dict]] = {}
        for row in summary:
            by_split.setdefault(row["split"], []).append(row)

        split_stats = {
            split: {
                "episodes": len(rows),
                "mean_ne_m": float(np.mean([r["final_ne_m"] for r in rows])),
                "mean_tl_m": float(np.mean([r["trajectory_length_m"] for r in rows])),
                "mean_steps": float(np.mean([r["num_steps"] for r in rows])),
            }
            for split, rows in by_split.items()
        }

        by_scene: Dict[str, List[Dict]] = {}
        for row in summary:
            by_scene.setdefault(row["scene_rel"], []).append(row)

        scene_stats = {}
        for sc_rel, rows in by_scene.items():
            tiers = [r["spawn_tier"] for r in rows]
            scene_stats[Path(sc_rel).stem] = {
                "episodes": len(rows),
                "mean_ne_m": float(np.mean([r["final_ne_m"] for r in rows])),
                "mean_tl_m": float(np.mean([r["trajectory_length_m"] for r in rows])),
                "mean_steps": float(np.mean([r["num_steps"] for r in rows])),
                "mean_spawn_dist_m": float(
                    np.mean([r["spawn_to_target_dist_m"] for r in rows])
                ),
                "spawn_tier_counts": {
                    t: tiers.count(t) for t in ("near", "mid", "far")
                },
            }

        meta = {
            "dataset_name": "MiniVLA-Nav v1",
            "dataset_version": "v1.0",
            "created_utc": now_utc(),
            "isaac_sim_version": self._isaac_sim_version,
            "generator": {
                "script": "dataset_generation/generate_dataset_v1.py",
                "seed": self.args.seed,
                "max_steps": self.cfg.max_steps,
                "success_radius_m": self.cfg.success_radius_m,
                "git_commit": self._generator_git_commit,
            },
            "scenes": [
                {
                    "scene_rel": sc["scene_rel"],
                    "episodes_budget": sc["episodes"],
                    "seen_categories": sc["seen_categories"],
                    "heldout_categories": sc["heldout_categories"],
                }
                for sc in SCENE_SCHEDULE
            ],
            "robot_rel": self.cfg.robot_rel,
            "robot_prim_path": self.cfg.robot_prim_path,
            "physics_dt": self._physics_dt,
            "camera": {
                "relative_path": self.cfg.camera_rel,
                "resolution": list(self.cfg.resolution),
            },
            "action_space": {
                "continuous": {
                    "v_bounds": list(self.cfg.v_bounds),
                    "w_bounds": list(self.cfg.w_bounds),
                },
                "tokens": {"v_bins": self.cfg.v_bins, "w_bins": self.cfg.w_bins},
            },
            "spawn_tiers": {
                "near": {
                    "weight": self.cfg.spawn_tier_weights[0],
                    "radius_m": list(self.cfg.spawn_near_radius),
                },
                "mid": {
                    "weight": self.cfg.spawn_tier_weights[1],
                    "radius_m": list(self.cfg.spawn_mid_radius),
                },
                "far": {
                    "weight": self.cfg.spawn_tier_weights[2],
                    "source": "global_spawn_points",
                },
            },
            "split_stats": split_stats,
            "scene_stats": scene_stats,
        }
        with (self.dataset_root / "dataset_meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate MiniVLA dataset v1")
    p.add_argument("--output-root", type=str, default="data/v1")
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--headless", type=int, default=1)
    p.add_argument(
        "--spawn-points-dir",
        type=str,
        default=None,
        help=(
            "Directory containing spawn_points_<scene>.yaml files. "
            "Defaults to auto-detecting the sibling data/v0/ directory. "
            "Example: --spawn-points-dir data/v0"
        ),
    )
    p.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help=(
            "Resume an interrupted run. Scans --output-root/episodes/, counts "
            "completed episodes per scene, and continues from where generation stopped."
        ),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    DatasetGeneratorV1(args).generate()


if __name__ == "__main__":
    main()
