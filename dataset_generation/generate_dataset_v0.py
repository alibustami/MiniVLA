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
    success_radius_m: float = 1.0
    v_bounds: Tuple[float, float] = (0.0, 1.0)
    w_bounds: Tuple[float, float] = (-1.5, 1.5)
    v_bins: int = 7
    w_bins: int = 7

    stop_v_eps: float = 0.05
    stop_w_eps: float = 0.10
    stop_hold_steps: int = 5

    avoid_depth_m: float = 0.65
    search_w: float = 0.55
    kp_omega: float = 1.4
    kp_v: float = 0.7


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def quat_to_yaw(qw: float, qx: float, qy: float, qz: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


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
                    "color": "black",
                    "prim_path": "/World/Office/Chair_01",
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
        self.rng = random.Random(args.seed)
        self.dataset_root = Path(args.output_root).resolve()
        self.episodes_root = self.dataset_root / "episodes"
        self.dataset_root.mkdir(parents=True, exist_ok=True)
        self.episodes_root.mkdir(parents=True, exist_ok=True)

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
        if not catalog.get("targets"):
            raise ValueError("targets.yaml has no targets")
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
        return self.rng.choice(pool)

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

    def _select_spawn(self, catalog: Dict[str, object]) -> Dict[str, object]:
        points = catalog.get("spawn_points", [])
        if not points:
            return {"xyz": [0.0, 0.0, 0.0], "yaw_deg": 0.0}
        return self.rng.choice(points)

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

        assets_root = Path(get_assets_root_path())
        scene_path = assets_root / self.cfg.scene_rel
        robot_path = assets_root / self.cfg.robot_rel

        if not scene_path.exists():
            raise FileNotFoundError(f"Missing scene USD: {scene_path}")
        if not robot_path.exists():
            raise FileNotFoundError(f"Missing robot USD: {robot_path}")

        split_to_ep_ids: Dict[str, List[str]] = {k: [] for k in DEFAULT_SPLITS}
        summary = []

        try:
            for idx, item in enumerate(plan, start=1):
                ep_id = f"ep_{idx:06d}"
                split = item["split"]
                split_to_ep_ids.setdefault(split, []).append(ep_id)

                # reset stage each episode for deterministic startup
                if not open_stage(str(scene_path)):
                    raise RuntimeError(f"Failed to open stage: {scene_path}")
                while is_stage_loading():
                    simulation_app.update()

                world = World(stage_units_in_meters=1.0)
                add_reference_to_stage(
                    usd_path=str(robot_path), prim_path=self.cfg.robot_prim_path
                )
                robot = Articulation(
                    prim_paths_expr=self.cfg.robot_prim_path, name="nova_carter"
                )

                spawn = self._select_spawn(catalog)
                xyz = np.asarray(spawn["xyz"], dtype=np.float32).reshape(1, 3)
                yaw = math.radians(float(spawn.get("yaw_deg", 0.0)))
                q = np.array(
                    [[math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]],
                    dtype=np.float32,
                )
                robot.set_world_poses(positions=xyz, orientations=q)

                stage = get_current_stage()
                camera_prim = f"{self.cfg.robot_prim_path}/{self.cfg.camera_rel}"
                if not stage.GetPrimAtPath(camera_prim).IsValid():
                    raise ValueError(f"Camera prim not found: {camera_prim}")

                world.reset()
                camera = Camera(
                    prim_path=camera_prim,
                    name="front_rgbd",
                    resolution=self.cfg.resolution,
                )
                camera.initialize()
                camera.add_distance_to_image_plane_to_frame()
                camera.add_semantic_segmentation_to_frame()

                target = self._choose_target(catalog, split)
                instr = self._choose_instruction(split, target)
                target_prim = str(target.get("prim_path"))
                if not stage.GetPrimAtPath(target_prim).IsValid():
                    carb.log_warn(
                        f"Target prim missing ({target_prim}), episode will likely timeout"
                    )

                ep_dir = self.episodes_root / ep_id
                (ep_dir / "rgb_front").mkdir(parents=True, exist_ok=True)
                (ep_dir / "depth_front").mkdir(parents=True, exist_ok=True)
                (ep_dir / "seg_front").mkdir(parents=True, exist_ok=True)

                actions = []
                action_tokens = []
                poses = []

                stopped_count = 0
                collision_count = 0
                collision_first_step: Optional[int] = None
                terminated_by = "fail_timeout"
                success = False

                # best-effort target world position from bbox center
                target_xyz = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                tprim = stage.GetPrimAtPath(target_prim)
                if tprim.IsValid():
                    try:
                        from pxr import UsdGeom

                        b = UsdGeom.Boundable(tprim).ComputeWorldBound(
                            stage.GetTimeCodesPerSecond(), "default"
                        )
                        r = b.ComputeAlignedBox()
                        target_xyz = np.array(
                            [
                                (r.GetMin()[0] + r.GetMax()[0]) * 0.5,
                                (r.GetMin()[1] + r.GetMax()[1]) * 0.5,
                                (r.GetMin()[2] + r.GetMax()[2]) * 0.5,
                            ],
                            dtype=np.float32,
                        )
                    except Exception:
                        pass

                wheel_names = ["joint_wheel_left", "joint_wheel_right"]
                wheel_idx = [robot.get_dof_index(n) for n in wheel_names]
                if any(i is None for i in wheel_idx):
                    raise RuntimeError("Could not resolve wheel joints for Nova Carter")

                world.play()
                for _ in range(3):
                    world.step(render=True)

                for step in range(self.cfg.max_steps):
                    world.step(render=True)

                    rgba = np.asarray(camera.get_rgba())
                    rgb = rgba[:, :, :3].astype(np.uint8)
                    depth = np.asarray(camera.get_depth(), dtype=np.float32)
                    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)

                    seg = None
                    try:
                        seg_data = camera._custom_annotators[
                            "semantic_segmentation"
                        ].get_data()
                        seg = np.asarray(seg_data["data"]).astype(np.int32)
                    except Exception:
                        seg = np.zeros(depth.shape, dtype=np.int32)

                    Image.fromarray(rgb, mode="RGB").save(
                        ep_dir / "rgb_front" / f"{step:06d}.png"
                    )
                    np.save(ep_dir / "depth_front" / f"{step:06d}.npy", depth)
                    Image.fromarray((seg % 256).astype(np.uint8), mode="L").save(
                        ep_dir / "seg_front" / f"{step:06d}.png"
                    )

                    pos, ori = robot.get_world_poses()
                    x, y, z = pos[0]
                    qw, qx, qy, qz = ori[0]
                    poses.append(np.array([x, y, z, qw, qx, qy, qz], dtype=np.float32))

                    # target visibility proxy: majority non-zero seg pixels
                    visible = bool(np.count_nonzero(seg) > 64)
                    if visible:
                        ys, xs = np.where(seg > 0)
                        cx = float(np.mean(xs))
                        cy = float(np.mean(ys))
                        center_x = depth.shape[1] * 0.5
                        ex = (cx - center_x) / max(center_x, 1.0)
                        omega = clamp(
                            -self.cfg.kp_omega * ex,
                            self.cfg.w_bounds[0],
                            self.cfg.w_bounds[1],
                        )

                        dvals = depth[seg > 0]
                        dvals = dvals[np.isfinite(dvals)]
                        dist_obs = float(np.median(dvals)) if dvals.size else 10.0
                        v = clamp(
                            self.cfg.kp_v * (dist_obs - self.cfg.success_radius_m),
                            self.cfg.v_bounds[0],
                            self.cfg.v_bounds[1],
                        )
                    else:
                        v = 0.0
                        omega = self.cfg.search_w

                    # cheap obstacle check from lower-center strip
                    h, w = depth.shape
                    box = depth[int(h * 0.60) : int(h * 0.95), int(w * 0.35) : int(w * 0.65)]
                    finite = box[np.isfinite(box)]
                    if finite.size and float(np.percentile(finite, 20)) < self.cfg.avoid_depth_m:
                        v = min(v, 0.05)
                        omega = self.cfg.search_w

                    # success based on GT XY distance to target
                    gt_dist = float(np.linalg.norm(np.array([x, y]) - target_xyz[:2]))
                    if gt_dist <= self.cfg.success_radius_m:
                        v = 0.0
                        omega = 0.0

                    if abs(v) < self.cfg.stop_v_eps and abs(omega) < self.cfg.stop_w_eps:
                        stopped_count += 1
                    else:
                        stopped_count = 0

                    if gt_dist <= self.cfg.success_radius_m and stopped_count >= self.cfg.stop_hold_steps:
                        terminated_by = "success"
                        success = True

                    # convert (v, omega) -> wheel angular velocities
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

                    if success:
                        break

                if not success and collision_count > 0:
                    terminated_by = "fail_collision"
                elif not success and terminated_by != "fail_collision":
                    terminated_by = "fail_timeout"

                acts = np.asarray(actions, dtype=np.float32).reshape(-1, 2)
                toks = np.asarray(action_tokens, dtype=np.int16).reshape(-1, 2)
                p_arr = np.asarray(poses, dtype=np.float32).reshape(-1, 7)

                np.save(ep_dir / "actions_continuous.npy", acts)
                np.save(ep_dir / "actions_tokens.npy", toks)
                np.save(ep_dir / "poses.npy", p_arr)

                final_xy = p_arr[-1, :2] if p_arr.shape[0] else np.array([0.0, 0.0])
                ne = float(np.linalg.norm(final_xy - target_xyz[:2]))
                tl = (
                    float(np.sum(np.linalg.norm(np.diff(p_arr[:, :2], axis=0), axis=1)))
                    if p_arr.shape[0] > 1
                    else 0.0
                )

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
                        "collision_displacement_threshold_m": 0.10,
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
                            "type": "semantic",
                            "format": "png",
                        },
                    },
                    "created_utc": now_utc(),
                }
                with (ep_dir / "meta.json").open("w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2)

                summary.append(
                    {
                        "episode_id": ep_id,
                        "split": split,
                        "success": bool(success),
                        "final_ne_m": ne,
                        "trajectory_length_m": tl,
                    }
                )
                print(
                    f"[{idx}/{len(plan)}] {ep_id} split={split} "
                    f"success={success} steps={acts.shape[0]} ne={ne:.3f}"
                )

            write_split_files(self.dataset_root, split_to_ep_ids)
            self._write_dataset_meta(scene_path, robot_path, summary)

        finally:
            simulation_app.close(wait_for_replicator=False)

    def _write_dataset_meta(
        self, scene_path: Path, robot_path: Path, summary: List[Dict[str, object]]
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
            "generator": {
                "script": "dataset_generation/generate_dataset_v0.py",
                "seed": self.args.seed,
                "max_steps": self.cfg.max_steps,
            },
            "scene_usd": str(scene_path),
            "robot_usd": str(robot_path),
            "robot_prim_path": self.cfg.robot_prim_path,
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
    return p.parse_args()


def main() -> None:
    args = parse_args()
    gen = DatasetGenerator(args)
    gen.generate()


if __name__ == "__main__":
    main()
