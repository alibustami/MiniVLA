#!/usr/bin/env python3
"""Generate MiniVLA-Nav dataset v0 in Isaac Sim.

Spec reference:
- /home/ali/isaacsim/MiniVLA/MiniVLA_Dataset_v0_Spec.md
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
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image


# NOTE:
# Isaac imports must happen after SimulationApp starts.
def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


TRAIN_TEMPLATES = [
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
]

OOD_TEMPLATES = [
    "Make your way to the {object}.",
    "Proceed to the {object}.",
    "Find the {object} and come to a stop.",
    "Roll over to the {color} {object}.",
    "Go straight to the {object}.",
    "Close in on the {object}.",
    "Reach the {object} and stop there.",
    "Move until you're beside the {object}.",
]

DEFAULT_SPLITS = {
    "train_id": 360,
    "val_id": 60,
    "test_id": 60,
    "test_ood_lang": 60,
    "test_ood_obj": 60,
}


@dataclass
class V0Config:
    scene_rel: str = "Isaac/Environments/Office/office.usd"
    robot_rel: str = "Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd"
    robot_prim_path: str = "/World/nova_carter"

    camera_rel: str = "chassis_link/sensors/front_hawk/right/camera_right"
    lidar_rel: str = "chassis_link/sensors/XT_32/PandarXT_32_10hz"
    imu_rel: str = "chassis_link/sensors/chassis_imu/Imu_Sensor"

    resolution: Tuple[int, int] = (640, 640)
    max_steps: int = 300
    success_radius_m: float = 1.5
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


# Maximum displacement (m) allowed after warmup steps before a spawn is
# considered invalid (robot landed inside an obstacle).
SPAWN_DISPLACEMENT_THRESHOLD: float = 0.08
MAX_SPAWN_RETRIES: int = 8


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
    v_bin = int(np.argmin(np.abs(v_edges - v)))
    w_bin = int(np.argmin(np.abs(w_edges - w)))
    return v_bin, w_bin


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


def ensure_catalog_files(dataset_root: Path) -> None:
    targets_path = dataset_root / "targets.yaml"
    if not targets_path.exists():
        starter = {
            "seen_categories": [
                "chair",
                "sofa",
                "table",
                "monitor",
                "plant",
                "trash_can",
            ],
            "heldout_categories": ["fire_extinguisher", "whiteboard"],
            "targets": [
                {
                    "id": "chair_01",
                    "category": "chair",
                    "color": "unknown",
                    "prim_path": "/Root/SM_Chair_407",
                }
            ],
            "spawn_points": [
                {"xyz": [0.0, 0.0, 0.0], "yaw_deg": 0.0},
                {"xyz": [1.0, -1.0, 0.0], "yaw_deg": 90.0},
            ],
        }
        save_yaml(targets_path, starter)

    t_train = dataset_root / "templates_train.yaml"
    t_ood = dataset_root / "templates_ood.yaml"
    if not t_train.exists():
        save_yaml(
            t_train,
            {
                "templates": [
                    {"id": f"train_{i+1:02d}", "text": t}
                    for i, t in enumerate(TRAIN_TEMPLATES)
                ]
            },
        )
    if not t_ood.exists():
        save_yaml(
            t_ood,
            {
                "templates": [
                    {"id": f"ood_{i+1:02d}", "text": t}
                    for i, t in enumerate(OOD_TEMPLATES)
                ]
            },
        )


class DatasetGenerator:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.cfg = V0Config(max_steps=args.max_steps)
        # Apply scene override from CLI if provided.
        if getattr(args, "scene_rel", None):
            self.cfg.scene_rel = args.scene_rel
        self.rng = random.Random(args.seed)
        self.dataset_root = Path(args.output_root).resolve()
        self.episodes_root = self.dataset_root / "episodes"
        self.dataset_root.mkdir(parents=True, exist_ok=True)
        self.episodes_root.mkdir(parents=True, exist_ok=True)
        self._catalog_validated = False
        self._physics_dt: Optional[float] = None
        self._debug_enabled = getattr(args, "debug_log", False)
        self._debug_log_path = self.dataset_root / "debug_log.jsonl"
        self._isaac_sim_version = self._lookup_isaac_sim_version()
        self._generator_git_commit = self._lookup_git_commit_hash()

    def _lookup_isaac_sim_version(self) -> Optional[str]:
        for p in Path(__file__).resolve().parents:
            version_file = p / "VERSION"
            if version_file.exists():
                return version_file.read_text(encoding="utf-8").strip()
        return None

    def _lookup_git_commit_hash(self) -> Optional[str]:
        repo_root = Path(__file__).resolve().parents[1]
        try:
            out = subprocess.check_output(
                ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            return out or None
        except Exception:
            return None

    def _infer_category_from_name(self, prim_name: str) -> Optional[str]:
        name = prim_name.lower()
        tokens = re.findall(r"[a-z]+", name)
        if any(t.startswith("chair") for t in tokens):
            return "chair"
        if any(t.startswith("sofa") or t.startswith("couch") for t in tokens):
            return "sofa"
        if any(t.startswith("armchair") for t in tokens):
            return "sofa"
        if any(t.startswith("table") and not t.startswith("tablet") for t in tokens):
            return "table"
        if any(t.startswith("monitor") for t in tokens):
            return "monitor"
        if any(t == "tv" for t in tokens):
            return "monitor"
        if any(t.startswith("plant") for t in tokens):
            return "plant"
        if any(t.startswith("trashcan") or t.startswith("trash") for t in tokens):
            return "trash_can"
        if any(
            t.startswith("extinguisher")
            for t in tokens
            if not t.startswith("sign")
        ):
            return "fire_extinguisher"
        if any(t.startswith("whiteboard") for t in tokens):
            return "whiteboard"
        return None

    def _discover_targets_from_stage(self, stage: object) -> List[Dict[str, object]]:
        targets: List[Dict[str, object]] = []
        default_prim = stage.GetDefaultPrim()
        root_path = str(default_prim.GetPath()) if default_prim else "/Root"
        seen_paths = set()
        category_counts: Dict[str, int] = {}

        for prim in stage.Traverse():
            prim_path = str(prim.GetPath())
            # Prefer top-level objects under /Root to avoid duplicate mesh children.
            if not prim_path.startswith(root_path + "/"):
                continue
            if prim_path.count("/") != root_path.count("/") + 1:
                continue
            category = self._infer_category_from_name(prim.GetName())
            if category is None or prim_path in seen_paths:
                continue
            seen_paths.add(prim_path)
            category_counts[category] = category_counts.get(category, 0) + 1
            targets.append(
                {
                    "id": f"{category}_{category_counts[category]:03d}",
                    "category": category,
                    "color": "unknown",
                    "prim_path": prim_path,
                }
            )

        targets.sort(key=lambda t: str(t["prim_path"]))
        return targets

    def _validate_catalog_targets(
        self, stage: object, catalog: Dict[str, object]
    ) -> Dict[str, object]:
        raw_targets = catalog.get("targets", [])
        valid_targets: List[Dict[str, object]] = []
        invalid_count = 0
        for target in raw_targets:
            if not isinstance(target, dict):
                invalid_count += 1
                continue
            prim_path = str(target.get("prim_path", ""))
            if not prim_path or not stage.GetPrimAtPath(prim_path).IsValid():
                invalid_count += 1
                continue
            valid_targets.append(target)

        discovered_targets = self._discover_targets_from_stage(stage)
        merged = {str(t["prim_path"]): t for t in valid_targets}
        for target in discovered_targets:
            merged.setdefault(str(target["prim_path"]), target)
        resolved_targets = list(merged.values())

        if not resolved_targets:
            raise RuntimeError(
                "No valid targets found in scene. Please update targets.yaml with valid prim paths."
            )

        held = set(str(x) for x in catalog.get("heldout_categories", []))
        seen = set(str(x) for x in catalog.get("seen_categories", []))
        if not seen:
            seen = {"chair", "sofa", "table", "monitor", "plant", "trash_can"}
        if not held:
            held = {"fire_extinguisher", "whiteboard"}

        catalog["seen_categories"] = sorted(seen)
        catalog["heldout_categories"] = sorted(held)
        catalog["targets"] = resolved_targets
        if invalid_count > 0 or len(raw_targets) != len(resolved_targets):
            save_yaml(self.dataset_root / "targets.yaml", catalog)
        return catalog

    def _build_episode_plan(self, total_episodes: int) -> List[Dict[str, str]]:
        splits = DEFAULT_SPLITS.copy()
        if total_episodes != sum(splits.values()):
            # Keep ratios from default split sizes.
            r = total_episodes / float(sum(splits.values()))
            for k in splits:
                splits[k] = int(round(splits[k] * r))
            # correction drift to exact total
            while sum(splits.values()) < total_episodes:
                splits["train_id"] += 1
            while sum(splits.values()) > total_episodes and splits["train_id"] > 1:
                splits["train_id"] -= 1

        plan: List[Dict[str, str]] = []
        for split, n in splits.items():
            for _ in range(n):
                plan.append({"split": split})
        self.rng.shuffle(plan)
        return plan

    def _load_catalog(self) -> Dict[str, object]:
        ensure_catalog_files(self.dataset_root)
        catalog = load_yaml(self.dataset_root / "targets.yaml")
        if not isinstance(catalog, dict):
            raise ValueError("targets.yaml must be a dictionary")
        catalog.setdefault("targets", [])

        # Load external spawn_points_<scene>.yaml if present (generated by
        # generate_spawn_points.py).  Falls back to spawn_points.yaml (the
        # generic/office default) if a scene-specific file isn't found.
        # Overrides the global spawn_points key in targets.yaml.
        scene_stem = Path(self.cfg.scene_rel).stem.lower().replace(" ", "_")
        spawn_override_path = self.dataset_root / f"spawn_points_{scene_stem}.yaml"
        if not spawn_override_path.exists():
            # Fallback: generic spawn_points.yaml (backward-compatible)
            spawn_override_path = self.dataset_root / "spawn_points.yaml"
        if spawn_override_path.exists():
            try:
                spawn_data = load_yaml(spawn_override_path)
                if isinstance(spawn_data, dict):
                    pts = spawn_data.get("spawn_points", [])
                elif isinstance(spawn_data, list):
                    pts = spawn_data
                else:
                    pts = []
                if isinstance(pts, list) and pts:
                    catalog["spawn_points"] = pts
                    print(
                        f"[spawn] Loaded {len(pts)} spawn points from "
                        f"{spawn_override_path}"
                    )
            except Exception as exc:
                print(f"[spawn] Warning: could not load {spawn_override_path}: {exc}")

        return catalog

    def _choose_target(
        self, catalog: Dict[str, object], split: str
    ) -> Dict[str, object]:
        targets = catalog["targets"]
        held = set(catalog.get("heldout_categories", []))
        if split == "test_ood_obj":
            pool = [t for t in targets if t.get("category") in held]
        else:
            pool = [t for t in targets if t.get("category") not in held]

        if not pool:
            pool = targets
        by_category: Dict[str, List[Dict[str, object]]] = {}
        for target in pool:
            by_category.setdefault(str(target.get("category", "object")), []).append(
                target
            )
        category = self.rng.choice(sorted(by_category.keys()))
        return self.rng.choice(by_category[category])

    def _target_world_position(self, stage: object, target_prim: str) -> np.ndarray:
        target_xyz = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        prim = stage.GetPrimAtPath(target_prim)
        if not prim.IsValid():
            return target_xyz
        try:
            from pxr import Usd, UsdGeom

            bbox_cache = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(),
                [UsdGeom.Tokens.default_],
                useExtentsHint=True,
            )
            bbox = bbox_cache.ComputeWorldBound(prim)
            rng = bbox.ComputeAlignedRange()
            target_xyz = np.array(
                [
                    0.5 * (rng.GetMin()[0] + rng.GetMax()[0]),
                    0.5 * (rng.GetMin()[1] + rng.GetMax()[1]),
                    0.5 * (rng.GetMin()[2] + rng.GetMax()[2]),
                ],
                dtype=np.float32,
            )
        except Exception:
            pass
        return target_xyz

    def _choose_instruction(self, split: str, target: Dict[str, object]) -> Dict[str, str]:
        t_train = load_yaml(self.dataset_root / "templates_train.yaml")
        t_ood = load_yaml(self.dataset_root / "templates_ood.yaml")
        train_pool = t_train["templates"]
        ood_pool = t_ood["templates"]

        if split == "test_ood_lang":
            template = self.rng.choice(ood_pool)
        else:
            template = self.rng.choice(train_pool)

        obj = str(target.get("category", "object")).replace("_", " ")
        color = str(target.get("color", ""))
        text = template["text"].format(object=obj, color=color).replace("  ", " ").strip()
        return {"template_id": template["id"], "text": text}

    def _select_spawn(
        self,
        catalog: Dict[str, object],
        target_xyz: Optional[np.ndarray] = None,
        target: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        # Priority 1 — per-target curated spawn points (most specific)
        if target is not None:
            per_target = target.get("spawn_points", [])
            if isinstance(per_target, list) and len(per_target) >= 1:
                sp = self.rng.choice(per_target)
                # Randomise yaw slightly so the robot doesn't always face the
                # exact same direction from each per-target point.
                sp = dict(sp)
                sp["yaw_deg"] = float(sp.get("yaw_deg", 0.0)) + self.rng.uniform(
                    -20.0, 20.0
                )
                return sp

        # Priority 2 — random geometry near the target.
        # Global spawn points (from spawn_points.yaml) are intentionally skipped
        # when a target position is available: the scene bounding box typically
        # extends far beyond the area where objects exist, so globally-sampled
        # points would place the robot hundreds of metres from the target.
        # Spawning 1.5–3.5 m around the target + the validation retry loop
        # (which rejects positions inside walls/furniture) is both faster and
        # produces better episodes.
        if target_xyz is not None:
            radius = self.rng.uniform(1.5, 3.5)
            theta = self.rng.uniform(-math.pi, math.pi)
            sx = float(target_xyz[0] + radius * math.cos(theta))
            sy = float(target_xyz[1] + radius * math.sin(theta))
            yaw = math.degrees(
                math.atan2(float(target_xyz[1] - sy), float(target_xyz[0] - sx))
            )
            yaw += self.rng.uniform(-25.0, 25.0)
            return {"xyz": [sx, sy, 0.0], "yaw_deg": yaw}

        # Priority 3 — global curated spawn points (only reached when no target
        # position is known, which should not happen in normal operation).
        global_pts = catalog.get("spawn_points", [])
        if isinstance(global_pts, list) and global_pts:
            sp = dict(self.rng.choice(global_pts))
            sp["yaw_deg"] = self.rng.uniform(-180.0, 180.0)
            return sp
        return {"xyz": [0.0, 0.0, 0.0], "yaw_deg": 0.0}

    def _write_debug_entry(self, entry: dict) -> None:
        """Append one JSON line to debug_log.jsonl (no-op when --debug-log not set)."""
        if not self._debug_enabled:
            return
        def _cast(v):
            if isinstance(v, (np.floating, np.integer)):
                return round(float(v), 6)
            return v
        with self._debug_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=_cast) + "\n")

    def generate(self) -> None:
        catalog = self._load_catalog()
        plan = self._build_episode_plan(self.args.episodes)

        sim_cfg = {"headless": bool(self.args.headless)}
        from isaacsim import SimulationApp

        simulation_app = SimulationApp(sim_cfg)

        # Isaac imports after app init.
        import carb
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation
        from isaacsim.core.utils.stage import (
            add_reference_to_stage,
            get_current_stage,
            is_stage_loading,
            open_stage,
        )
        from isaacsim.storage.native import get_assets_root_path
        from isaacsim.sensors.camera import Camera

        assets_root_path = get_assets_root_path()
        if not assets_root_path:
            raise RuntimeError("Could not resolve Isaac Sim assets root path")
        assets_root = Path(assets_root_path)
        scene_path = assets_root / self.cfg.scene_rel
        robot_path = assets_root / self.cfg.robot_rel

        if not scene_path.exists():
            raise FileNotFoundError(f"Missing scene USD: {scene_path}")
        if not robot_path.exists():
            raise FileNotFoundError(f"Missing robot USD: {robot_path}")

        split_to_ep_ids: Dict[str, List[str]] = {k: [] for k in DEFAULT_SPLITS}
        summary = []
        total_successes = len(plan)
        success_count = 0
        attempt_count = 0
        consecutive_failures = 0
        MAX_CONSECUTIVE_FAILURES = 50

        try:
            while success_count < total_successes:
                attempt_count += 1
                ep_id = f"ep_{success_count + 1:06d}"
                split = plan[success_count]["split"]

                # Debug entry — populated throughout the attempt, written at the end.
                _dbg: dict = {"attempt": attempt_count, "ep_id": ep_id, "split": split}
                _dbg_steps: list = []       # per-step snapshots (every 50 steps)
                _dbg_visible_steps: int = 0 # steps where target was in view

                if World.instance():
                    World.instance().clear_instance()

                # Reset stage each episode for deterministic startup.
                if not open_stage(str(scene_path)):
                    raise RuntimeError(f"Failed to open stage: {scene_path}")
                while is_stage_loading():
                    simulation_app.update()

                stage = get_current_stage()

                # Detect scene unit scale (e.g., 0.01 for cm-based USD files).
                # All positions from get_world_poses() and BBoxCache are in
                # scene units; multiply by meters_per_unit to convert to metres
                # for distance thresholds (success_radius_m, ne, tl, etc.).
                try:
                    from pxr import UsdGeom as _UsdGeom
                    meters_per_unit = float(_UsdGeom.GetStageMetersPerUnit(stage))
                    if meters_per_unit <= 0.0:
                        meters_per_unit = 1.0
                except Exception:
                    meters_per_unit = 1.0

                _dbg["meters_per_unit"] = meters_per_unit

                if not self._catalog_validated:
                    catalog = self._validate_catalog_targets(stage, catalog)
                    self._catalog_validated = True

                target = self._choose_target(catalog, split)
                instr = self._choose_instruction(split, target)
                target_prim = str(target.get("prim_path"))
                if not stage.GetPrimAtPath(target_prim).IsValid():
                    carb.log_warn(
                        f"Target prim missing ({target_prim}), using origin fallback"
                    )
                target_xyz = self._target_world_position(stage, target_prim)
                _dbg["target_prim"] = target_prim
                _dbg["target_prim_valid"] = stage.GetPrimAtPath(target_prim).IsValid()
                _dbg["target_xyz_sim"] = [round(float(v), 3) for v in target_xyz]
                _dbg["target_xyz_m"] = [round(float(v) * meters_per_unit, 4) for v in target_xyz]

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
                        self._physics_dt = None

                # Initial spawn selection — will be re-tried inside the
                # validation loop below if the robot lands in an obstacle.
                _spawn_candidate = self._select_spawn(
                    catalog, target_xyz=target_xyz, target=target
                )

                camera_prim = f"{self.cfg.robot_prim_path}/{self.cfg.camera_rel}"
                if not stage.GetPrimAtPath(camera_prim).IsValid():
                    raise ValueError(f"Camera prim not found: {camera_prim}")

                camera = Camera(
                    prim_path=camera_prim,
                    name="front_rgbd",
                    resolution=self.cfg.resolution,
                )
                try:
                    cam_prim = stage.GetPrimAtPath(camera_prim)
                    width, height = self.cfg.resolution
                    h_aperture = float(cam_prim.GetAttribute("horizontalAperture").Get())
                    if h_aperture > 0.0 and width > 0 and height > 0:
                        cam_prim.GetAttribute("verticalAperture").Set(
                            h_aperture * float(height) / float(width)
                        )
                except Exception:
                    pass
                camera.initialize()
                # Keep square pixels when forcing square resolution to avoid aperture warnings.
                try:
                    width, height = self.cfg.resolution
                    h_aperture = float(camera.get_horizontal_aperture())
                    if h_aperture > 0.0 and width > 0 and height > 0:
                        camera.set_vertical_aperture(
                            h_aperture * float(height) / float(width)
                        )
                except Exception:
                    pass
                camera.add_distance_to_image_plane_to_frame()
                camera.add_instance_id_segmentation_to_frame()

                ep_dir = self.episodes_root / ep_id
                if ep_dir.exists():
                    shutil.rmtree(ep_dir, ignore_errors=True)
                (ep_dir / "rgb_front").mkdir(parents=True, exist_ok=True)
                (ep_dir / "depth_front").mkdir(parents=True, exist_ok=True)
                (ep_dir / "seg_front").mkdir(parents=True, exist_ok=True)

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
                wheel_idx = [robot.get_dof_index(n) for n in wheel_names]
                if any(i is None for i in wheel_idx):
                    raise RuntimeError("Could not resolve wheel joints for Nova Carter")
                wheel_idx = [int(i) for i in wheel_idx]

                # ----------------------------------------------------------
                # Spawn validation: teleport robot, run 3 warmup steps, then
                # check that the robot hasn't been physically pushed away from
                # the intended position (which would indicate it spawned inside
                # a wall or piece of furniture).  Retry with a fresh spawn
                # candidate up to MAX_SPAWN_RETRIES times.
                # ----------------------------------------------------------
                spawn_valid = False
                for _spawn_try in range(MAX_SPAWN_RETRIES):
                    if _spawn_try > 0:
                        # Pick a new candidate on every retry.
                        _spawn_candidate = self._select_spawn(
                            catalog, target_xyz=target_xyz, target=target
                        )
                    spawn = _spawn_candidate
                    intended_xyz = np.asarray(spawn["xyz"], dtype=np.float32)
                    xyz_spawn = intended_xyz.reshape(1, 3)
                    yaw_spawn = math.radians(float(spawn.get("yaw_deg", 0.0)))
                    q_spawn = np.array(
                        [
                            [
                                math.cos(yaw_spawn / 2.0),
                                0.0,
                                0.0,
                                math.sin(yaw_spawn / 2.0),
                            ]
                        ],
                        dtype=np.float32,
                    )
                    robot.set_world_poses(positions=xyz_spawn, orientations=q_spawn)
                    world.play()
                    for _ in range(3):
                        world.step(render=True)
                    actual_pos, _ = robot.get_world_poses()
                    displacement = float(
                        np.linalg.norm(actual_pos[0, :2] - intended_xyz[:2])
                    )
                    if displacement < SPAWN_DISPLACEMENT_THRESHOLD:
                        spawn_valid = True
                        break
                    carb.log_warn(
                        f"[spawn] Attempt {_spawn_try + 1}/{MAX_SPAWN_RETRIES}: "
                        f"displacement {displacement:.3f}m > threshold "
                        f"{SPAWN_DISPLACEMENT_THRESHOLD}m — retrying spawn"
                    )
                    world.pause()

                # Record final spawn position (in metres) for debug log.
                _dbg["spawn_xyz_sim"] = [round(float(v), 3) for v in spawn["xyz"]]
                _dbg["spawn_xyz_m"] = [round(float(v) * meters_per_unit, 4) for v in spawn["xyz"]]
                _dbg["spawn_yaw_deg"] = round(float(spawn.get("yaw_deg", 0.0)), 2)
                _dbg["spawn_valid"] = spawn_valid
                spawn_dist_m = float(np.linalg.norm(
                    (np.asarray(spawn["xyz"][:2]) - target_xyz[:2]) * meters_per_unit
                ))
                _dbg["spawn_to_target_dist_m"] = round(spawn_dist_m, 4)

                if not spawn_valid:
                    carb.log_warn(
                        f"[spawn] All {MAX_SPAWN_RETRIES} spawn attempts failed "
                        f"for {ep_id}. Discarding episode."
                    )
                    shutil.rmtree(ep_dir, ignore_errors=True)
                    sr_pct = 100.0 * success_count / attempt_count
                    print(
                        f"[attempt {attempt_count}] {ep_id} split={split} "
                        f"terminated_by=bad_spawn (discarded) "
                        f"| SR so far: {success_count}/{attempt_count} = {sr_pct:.1f}%"
                    )
                    _dbg["terminated_by"] = "bad_spawn"
                    _dbg["steps"] = []
                    self._write_debug_entry(_dbg)
                    consecutive_failures += 1
                    if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                        print(
                            f"[generator] {MAX_CONSECUTIVE_FAILURES} consecutive failures "
                            f"— scene may be degenerate. Stopping early."
                        )
                        break
                    continue

                for step in range(self.cfg.max_steps):
                    world.step(render=True)

                    frame = camera.get_current_frame()
                    rgb_rgba = np.asarray(
                        frame.get(
                            "rgb",
                            np.zeros(
                                (self.cfg.resolution[1], self.cfg.resolution[0], 4),
                                dtype=np.uint8,
                            ),
                        )
                    )
                    if rgb_rgba.ndim != 3 or rgb_rgba.shape[-1] < 3:
                        rgb = np.zeros(
                            (self.cfg.resolution[1], self.cfg.resolution[0], 3),
                            dtype=np.uint8,
                        )
                    else:
                        rgb = rgb_rgba[:, :, :3].astype(np.uint8, copy=False)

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

                    seg_inst = np.zeros(depth.shape, dtype=np.uint32)
                    seg_info = {}
                    raw_seg = frame.get("instance_id_segmentation", {})
                    if isinstance(raw_seg, dict):
                        if "data" in raw_seg:
                            seg_inst = np.asarray(raw_seg["data"], dtype=np.uint32)
                            if seg_inst.shape != depth.shape:
                                seg_inst = np.zeros(depth.shape, dtype=np.uint32)
                        seg_info = raw_seg.get("info", {})

                    if target_instance_ids is None or target_instance_ids.size == 0:
                        ids = []
                        id_to_labels = {}
                        if isinstance(seg_info, dict):
                            id_to_labels = seg_info.get("idToLabels", {})
                        if isinstance(id_to_labels, dict):
                            for key, value in id_to_labels.items():
                                label = str(value)
                                if label == target_prim or label.startswith(target_prim + "/"):
                                    try:
                                        ids.append(int(key))
                                    except Exception:
                                        pass
                        target_instance_ids = (
                            np.asarray(sorted(set(ids)), dtype=np.int32)
                            if ids
                            else np.asarray([], dtype=np.int32)
                        )

                    target_mask = np.zeros(depth.shape, dtype=bool)
                    if target_instance_ids is not None and target_instance_ids.size > 0:
                        target_mask = np.isin(seg_inst, target_instance_ids)
                    visible = (
                        int(np.count_nonzero(target_mask))
                        >= self.cfg.min_visible_target_pixels
                    )

                    Image.fromarray(rgb).save(ep_dir / "rgb_front" / f"{step:06d}.png")
                    np.save(ep_dir / "depth_front" / f"{step:06d}.npy", depth)
                    seg_u16 = np.clip(seg_inst, 0, np.iinfo(np.uint16).max).astype(
                        np.uint16
                    )
                    Image.fromarray(seg_u16).save(
                        ep_dir / "seg_front" / f"{step:06d}.png"
                    )

                    pos, ori = robot.get_world_poses()
                    x, y, z = pos[0]
                    qw, qx, qy, qz = ori[0]
                    poses.append(np.array([x, y, z, qw, qx, qy, qz], dtype=np.float32))
                    curr_xy = np.asarray([x, y], dtype=np.float32)

                    gt_vec = (target_xyz[:2] - curr_xy).astype(np.float64) * meters_per_unit
                    gt_dist = float(np.linalg.norm(gt_vec))  # metres
                    robot_yaw = quat_to_yaw(float(qw), float(qx), float(qy), float(qz))

                    if visible:
                        ys, xs = np.where(target_mask)
                        cx = float(np.mean(xs))
                        center_x = depth.shape[1] * 0.5
                        ex = (cx - center_x) / max(center_x, 1.0)
                        omega = clamp(
                            -self.cfg.kp_omega * ex,
                            self.cfg.w_bounds[0],
                            self.cfg.w_bounds[1],
                        )

                        dvals = depth[target_mask]
                        dvals = dvals[np.isfinite(dvals) & (dvals > 0.05)]
                        dist_obs = float(np.median(dvals)) if dvals.size else gt_dist
                        v = clamp(
                            self.cfg.kp_v * (dist_obs - self.cfg.success_radius_m),
                            self.cfg.v_bounds[0],
                            self.cfg.v_bounds[1],
                        )
                    else:
                        desired_yaw = math.atan2(float(gt_vec[1]), float(gt_vec[0]))
                        yaw_err = wrap_pi(desired_yaw - robot_yaw)
                        omega = clamp(
                            self.cfg.kp_omega * yaw_err,
                            self.cfg.w_bounds[0],
                            self.cfg.w_bounds[1],
                        )
                        v = clamp(
                            self.cfg.kp_v * gt_dist,
                            self.cfg.v_bounds[0],
                            self.cfg.v_bounds[1],
                        )
                        if abs(yaw_err) > 0.45:
                            v = min(v, 0.20)

                    h, w = depth.shape
                    box = depth[
                        int(h * 0.55) : int(h * 0.95), int(w * 0.25) : int(w * 0.75)
                    ]
                    finite = box[np.isfinite(box) & (box > 0.05)]
                    near_obstacle = bool(
                        finite.size and float(np.percentile(finite, 5)) < self.cfg.avoid_depth_m
                    )
                    if near_obstacle:
                        if visible:
                            # Target is in view — depth servo already controls
                            # approach speed naturally.  The "obstacle" is most
                            # likely the target surface or nearby furniture legs,
                            # NOT a wall blocking the path.  Capping to 0.05 m/s
                            # here was preventing the robot from ever closing the
                            # final gap, so we let the depth servo handle it.
                            pass
                        else:
                            v = min(v, 0.12)
                            omega = (
                                self.cfg.search_w if omega >= 0.0 else -self.cfg.search_w
                            )

                    if gt_dist <= self.cfg.success_radius_m:
                        v = 0.0
                        omega = 0.0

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

                    if abs(v) < self.cfg.stop_v_eps and abs(omega) < self.cfg.stop_w_eps:
                        stopped_count += 1
                    else:
                        stopped_count = 0

                    if (
                        gt_dist <= self.cfg.success_radius_m
                        and stopped_count >= self.cfg.stop_hold_steps
                    ):
                        terminated_by = "success"
                        success = True

                    wheel_base = 0.52
                    wheel_r = 0.14
                    w_left = (v - 0.5 * wheel_base * omega) / wheel_r
                    w_right = (v + 0.5 * wheel_base * omega) / wheel_r
                    cmd = np.array([[w_left, w_right]], dtype=np.float32)
                    robot.set_joint_velocities(cmd, joint_indices=wheel_idx)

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

                    # Collect debug snapshot every 50 steps and on the first step.
                    if visible:
                        _dbg_visible_steps += 1
                    if step == 0 or (step + 1) % 50 == 0 or success or terminated_by == "fail_collision":
                        _dbg_steps.append({
                            "step": step,
                            "gt_dist_m": round(gt_dist, 4),
                            "visible": visible,
                            "dist_obs_m": round(
                                float(np.median(depth[target_mask][
                                    np.isfinite(depth[target_mask]) & (depth[target_mask] > 0.05)
                                ])) if (visible and target_mask.any()) else -1.0, 4
                            ),
                            "v": round(v, 4),
                            "omega": round(omega, 4),
                            "near_obstacle": near_obstacle,
                            "stopped_count": stopped_count,
                        })

                    prev_xy = curr_xy
                    prev_cmd_v = abs(v)
                    if success or terminated_by == "fail_collision":
                        break

                if not success and collision_count > 0:
                    terminated_by = "fail_collision"
                elif not success and terminated_by != "fail_collision":
                    terminated_by = "fail_timeout"

                # Finalise and write debug entry.
                _dbg["terminated_by"] = terminated_by
                _dbg["success"] = success
                _dbg["steps_taken"] = len(actions)
                _dbg["visible_steps"] = _dbg_visible_steps
                _dbg["visible_pct"] = round(
                    100.0 * _dbg_visible_steps / max(len(actions), 1), 1
                )
                _dbg["steps"] = _dbg_steps
                self._write_debug_entry(_dbg)

                acts = np.asarray(actions, dtype=np.float32).reshape(-1, 2)
                toks = np.asarray(action_tokens, dtype=np.int16).reshape(-1, 2)
                p_arr = np.asarray(poses, dtype=np.float32).reshape(-1, 7)

                final_xy = p_arr[-1, :2] if p_arr.shape[0] else np.array([0.0, 0.0])
                ne = float(np.linalg.norm(final_xy - target_xyz[:2])) * meters_per_unit
                tl = (
                    float(np.sum(np.linalg.norm(np.diff(p_arr[:, :2], axis=0), axis=1)))
                    if p_arr.shape[0] > 1
                    else 0.0
                ) * meters_per_unit

                if success:
                    np.save(ep_dir / "actions_continuous.npy", acts)
                    np.save(ep_dir / "actions_tokens.npy", toks)
                    np.save(ep_dir / "poses.npy", p_arr)

                    meta = {
                        "dataset_version": "v0.1",
                        "episode_id": ep_id,
                        "scene_id": scene_path.name,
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
                        "rollout": {
                            "num_steps": int(acts.shape[0]),
                            "terminated_by": terminated_by,
                            "success": bool(success),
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
                    summary.append(
                        {
                            "episode_id": ep_id,
                            "split": split,
                            "success": bool(success),
                            "final_ne_m": ne,
                            "trajectory_length_m": tl,
                        }
                    )
                    sr_pct = 100.0 * (success_count + 1) / attempt_count
                    print(
                        f"[{success_count + 1}/{total_successes}] {ep_id} split={split} "
                        f"success={success} steps={acts.shape[0]} ne={ne:.3f} "
                        f"(attempt {attempt_count}) "
                        f"| SR so far: {success_count + 1}/{attempt_count} = {sr_pct:.1f}%"
                    )
                    success_count += 1
                    consecutive_failures = 0
                else:
                    shutil.rmtree(ep_dir, ignore_errors=True)
                    sr_pct = 100.0 * success_count / attempt_count
                    print(
                        f"[attempt {attempt_count}] {ep_id} split={split} "
                        f"success={success} terminated_by={terminated_by} "
                        f"steps={acts.shape[0]} ne={ne:.3f} (discarded) "
                        f"| SR so far: {success_count}/{attempt_count} = {sr_pct:.1f}%"
                    )
                    consecutive_failures += 1
                    if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                        print(
                            f"[generator] {MAX_CONSECUTIVE_FAILURES} consecutive failures "
                            f"— scene may be degenerate. Stopping early."
                        )
                        break

            write_split_files(self.dataset_root, split_to_ep_ids)
            self._write_dataset_meta(assets_root, scene_path, robot_path, summary)

        finally:
            simulation_app.close(wait_for_replicator=False)

    def _write_dataset_meta(
        self,
        assets_root: Path,
        scene_path: Path,
        robot_path: Path,
        summary: List[Dict[str, object]],
    ) -> None:
        by_split = {}
        for row in summary:
            by_split.setdefault(row["split"], []).append(row)

        split_stats = {}
        for split, rows in by_split.items():
            if not rows:
                continue
            sr = sum(1 for r in rows if r["success"]) / float(len(rows))
            ne = float(np.mean([r["final_ne_m"] for r in rows]))
            tl = float(np.mean([r["trajectory_length_m"] for r in rows]))
            split_stats[split] = {
                "episodes": len(rows),
                "success_rate": sr,
                "mean_ne_m": ne,
                "mean_tl_m": tl,
            }

        meta = {
            "dataset_name": "MiniVLA-Nav v0",
            "dataset_version": "v0.1",
            "created_utc": now_utc(),
            "isaac_sim_version": self._isaac_sim_version,
            "generator": {
                "script": "dataset_generation/generate_dataset_v0.py",
                "seed": self.args.seed,
                "max_steps": self.cfg.max_steps,
                "git_commit": self._generator_git_commit,
            },
            "scene_usd": str(scene_path),
            "assets_root": str(assets_root),
            "robot_usd": str(robot_path),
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
                "tokens": {
                    "v_bins": self.cfg.v_bins,
                    "w_bins": self.cfg.w_bins,
                },
            },
            "catalog_files": {
                "targets": "targets.yaml",
                "templates_train": "templates_train.yaml",
                "templates_ood": "templates_ood.yaml",
            },
            "split_stats": split_stats,
        }

        with (self.dataset_root / "dataset_meta.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(meta, f, indent=2)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate MiniVLA dataset v0")
    p.add_argument("--output-root", type=str, default="data/v0")
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--headless", type=int, default=1)
    p.add_argument(
        "--debug-log",
        action="store_true",
        default=False,
        help=(
            "Write a per-trial debug entry to {output_root}/debug_log.jsonl. "
            "Each line is a JSON object with spawn/target positions in metres, "
            "per-step snapshots every 50 steps, visibility counts, and "
            "termination reason.  Useful for diagnosing 0%% SR."
        ),
    )
    p.add_argument(
        "--scene-rel",
        type=str,
        default=None,
        help=(
            "Scene USD path relative to assets root. "
            "Default: Isaac/Environments/Office/office.usd. "
            "Example: Isaac/Environments/Hospital/hospital.usd"
        ),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    gen = DatasetGenerator(args)
    gen.generate()


if __name__ == "__main__":
    main()
