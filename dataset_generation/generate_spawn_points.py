#!/usr/bin/env python3
"""Generate valid floor spawn points for one or more Isaac Sim environments.

Probes a regular XY grid, teleports the Nova Carter to each position, runs a
few physics steps, and keeps positions where the robot doesn't move (i.e. not
inside a wall or piece of furniture).  Subsamples to a target count using
furthest-point sampling so the output is spatially diverse.

Each scene gets its own output YAML:  spawn_points_<scene_name>.yaml

Available scenes (relative to assets root)
-------------------------------------------
  Isaac/Environments/Office/office.usd                           (default)
  Isaac/Environments/Hospital/hospital.usd
  Isaac/Environments/Simple_Warehouse/warehouse.usd
  Isaac/Environments/Simple_Warehouse/full_warehouse.usd
  Isaac/Environments/Simple_Warehouse/warehouse_multiple_shelves.usd
  Isaac/Environments/Digital_Twin_Warehouse/small_warehouse_digital_twin.usd
  Isaac/Environments/Simple_Room/simple_room.usd

Usage examples
--------------
# Single scene (office — backward-compatible default):
/home/ali/isaacsim/python.sh dataset_generation/generate_spawn_points.py \\
    --output-dir data/v0 --headless 1

# Specific scene:
/home/ali/isaacsim/python.sh dataset_generation/generate_spawn_points.py \\
    --scene Isaac/Environments/Hospital/hospital.usd \\
    --output-dir data/v0 --headless 1

# Multiple scenes in one run (saves SimulationApp startup time):
/home/ali/isaacsim/python.sh dataset_generation/generate_spawn_points.py \\
    --scene Isaac/Environments/Office/office.usd \\
            Isaac/Environments/Hospital/hospital.usd \\
            Isaac/Environments/Simple_Warehouse/warehouse.usd \\
    --output-dir data/v0 --headless 1
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Known scenes (short names used for output filenames)
# ---------------------------------------------------------------------------

KNOWN_SCENES: dict[str, str] = {
    "office":            "Isaac/Environments/Office/office.usd",
    "hospital":          "Isaac/Environments/Hospital/hospital.usd",
    "warehouse":         "Isaac/Environments/Simple_Warehouse/warehouse.usd",
    "full_warehouse":    "Isaac/Environments/Simple_Warehouse/full_warehouse.usd",
    "warehouse_shelves": "Isaac/Environments/Simple_Warehouse/warehouse_multiple_shelves.usd",
    "digital_warehouse": "Isaac/Environments/Digital_Twin_Warehouse/small_warehouse_digital_twin.usd",
    "simple_room":       "Isaac/Environments/Simple_Room/simple_room.usd",
}

DEFAULT_SCENE = KNOWN_SCENES["office"]


def scene_short_name(scene_rel: str) -> str:
    """Derive a short filename-safe name from a scene relative path."""
    stem = Path(scene_rel).stem  # e.g. "office", "hospital", "warehouse"
    return stem.lower().replace(" ", "_")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate valid robot spawn points for Isaac Sim environments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(
            [
                "Available short scene names (use as --scene value):",
                *[f"  {k:20s}  {v}" for k, v in KNOWN_SCENES.items()],
            ]
        ),
    )
    p.add_argument(
        "--scene",
        nargs="+",
        default=[DEFAULT_SCENE],
        metavar="SCENE",
        help=(
            "One or more scene USD paths (relative to assets root) or short names. "
            f"Default: {DEFAULT_SCENE}"
        ),
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="data/v0",
        help="Directory to write spawn_points_<scene>.yaml files (default: data/v0)",
    )
    p.add_argument(
        "--grid-step",
        type=float,
        default=0.5,
        help="XY grid resolution in metres (default: 0.5). Use 1.0 for faster runs.",
    )
    p.add_argument(
        "--displacement-threshold",
        type=float,
        default=0.05,
        help="Max allowed robot displacement (m) after warmup (default: 0.05)",
    )
    p.add_argument(
        "--warmup-steps",
        type=int,
        default=15,
        help="Physics steps per candidate before measuring displacement (default: 15)",
    )
    p.add_argument(
        "--num-output",
        type=int,
        default=40,
        help="Number of spawn points to keep after furthest-point subsampling (default: 40)",
    )
    p.add_argument("--headless", type=int, default=1)
    # Optional manual XY bound overrides
    p.add_argument("--x-min", type=float, default=None)
    p.add_argument("--x-max", type=float, default=None)
    p.add_argument("--y-min", type=float, default=None)
    p.add_argument("--y-max", type=float, default=None)
    return p.parse_args()


def resolve_scene(scene_arg: str) -> str:
    """Resolve a short name or a full relative path to the canonical rel path."""
    if scene_arg in KNOWN_SCENES:
        return KNOWN_SCENES[scene_arg]
    return scene_arg


# ---------------------------------------------------------------------------
# Furthest-point sampling (pure NumPy — no scipy required)
# ---------------------------------------------------------------------------

def furthest_point_sampling(points: np.ndarray, k: int) -> np.ndarray:
    """Return k rows from *points* maximally spread out in XY."""
    if k >= len(points):
        return points.copy()
    n = len(points)
    selected: List[int] = [0]
    min_sq_dists = np.full(n, np.inf)
    for _ in range(k - 1):
        last = points[selected[-1]]
        sq_dists = np.sum((points - last) ** 2, axis=1)
        min_sq_dists = np.minimum(min_sq_dists, sq_dists)
        selected.append(int(np.argmax(min_sq_dists)))
    return points[selected]


# ---------------------------------------------------------------------------
# Per-scene probing (called once per scene inside the same SimulationApp session)
# ---------------------------------------------------------------------------

def probe_scene(
    scene_rel: str,
    robot_path: Path,
    assets_root: Path,
    args: argparse.Namespace,
    open_stage,
    is_stage_loading,
    add_reference_to_stage,
    get_current_stage,
    simulation_app,
    World,
    Articulation,
    UsdGeom,
    Usd,
) -> List[dict]:
    """Probe one scene and return a list of valid spawn point dicts."""

    scene_path = assets_root / scene_rel
    if not scene_path.exists():
        print(f"[spawn_gen] SKIP: scene file not found: {scene_path}")
        return []

    short = scene_short_name(scene_rel)
    print(f"\n[spawn_gen] ══════════════════════════════════════════")
    print(f"[spawn_gen] Scene: {short}  ({scene_path.name})")
    print(f"[spawn_gen] ══════════════════════════════════════════")

    # Clear any existing world instance before opening a new stage.
    if World.instance():
        World.instance().clear_instance()

    if not open_stage(str(scene_path)):
        print(f"[spawn_gen] ERROR: failed to open stage {scene_path}")
        return []
    while is_stage_loading():
        simulation_app.update()

    stage = get_current_stage()

    # ---- Determine XY floor bounds ----
    xmin, xmax, ymin, ymax = -25.0, 25.0, -25.0, 25.0
    try:
        default_prim = stage.GetDefaultPrim()
        if default_prim and default_prim.IsValid():
            bbox_cache = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(),
                [UsdGeom.Tokens.default_],
                useExtentsHint=True,
            )
            bbox = bbox_cache.ComputeWorldBound(default_prim)
            rng = bbox.ComputeAlignedRange()
            xmin = float(rng.GetMin()[0])
            xmax = float(rng.GetMax()[0])
            ymin = float(rng.GetMin()[1])
            ymax = float(rng.GetMax()[1])
            print(
                f"[spawn_gen] Bounds: X=[{xmin:.1f}, {xmax:.1f}]  "
                f"Y=[{ymin:.1f}, {ymax:.1f}]"
            )
    except Exception as exc:
        print(f"[spawn_gen] Warning: bbox detection failed ({exc}). Using defaults.")

    if args.x_min is not None: xmin = args.x_min
    if args.x_max is not None: xmax = args.x_max
    if args.y_min is not None: ymin = args.y_min
    if args.y_max is not None: ymax = args.y_max

    # ---- Set up world + robot ----
    world = World(stage_units_in_meters=1.0)
    add_reference_to_stage(usd_path=str(robot_path), prim_path="/World/nova_carter")
    robot = world.scene.add(
        Articulation(prim_paths_expr="/World/nova_carter", name="nova_carter")
    )
    world.reset()

    num_dof = robot.num_dof
    identity_q = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    zero_vel = np.zeros((1, num_dof), dtype=np.float32)

    # ---- Build candidate grid ----
    xs = np.arange(xmin + args.grid_step, xmax, args.grid_step)
    ys = np.arange(ymin + args.grid_step, ymax, args.grid_step)
    candidates = np.array(
        [[float(x), float(y)] for x in xs for y in ys], dtype=np.float64
    )
    total_candidates = len(candidates)
    print(
        f"[spawn_gen] Grid: {len(xs)} x {len(ys)} = {total_candidates} candidates "
        f"(step={args.grid_step}m)"
    )

    # ---- Probe ----
    valid_xy: List[np.ndarray] = []
    world.play()

    for i, (cx, cy) in enumerate(candidates):
        robot.set_joint_velocities(zero_vel)
        xyz_arr = np.array([[cx, cy, 0.0]], dtype=np.float32)
        robot.set_world_poses(positions=xyz_arr, orientations=identity_q)
        for _ in range(args.warmup_steps):
            world.step(render=False)
        actual_pos, _ = robot.get_world_poses()
        actual_xy = actual_pos[0, :2].astype(np.float64)
        displacement = float(np.linalg.norm(actual_xy - np.array([cx, cy])))
        if displacement < args.displacement_threshold:
            valid_xy.append(actual_xy.copy())
        if (i + 1) % 100 == 0 or i == total_candidates - 1:
            pct = 100.0 * (i + 1) / total_candidates
            valid_pct = 100.0 * len(valid_xy) / (i + 1)
            print(
                f"[spawn_gen] {i+1}/{total_candidates} ({pct:.0f}%)  "
                f"valid: {len(valid_xy)} ({valid_pct:.0f}%)"
            )

    world.pause()

    if not valid_xy:
        print(
            f"[spawn_gen] ERROR: No valid spawn points found for {short}!\n"
            "  Try increasing --displacement-threshold or setting manual bounds."
        )
        return []

    valid_arr = np.array(valid_xy, dtype=np.float64)
    print(
        f"[spawn_gen] Valid floor area: {len(valid_arr)}/{total_candidates} "
        f"({100.0*len(valid_arr)/total_candidates:.1f}%)"
    )

    # ---- Subsample ----
    if len(valid_arr) > args.num_output:
        sampled = furthest_point_sampling(valid_arr, args.num_output)
        print(f"[spawn_gen] Subsampled {len(valid_arr)} → {len(sampled)} (furthest-point)")
    else:
        sampled = valid_arr
        print(f"[spawn_gen] Keeping all {len(sampled)} valid points")

    spawn_list = [
        {"xyz": [round(float(p[0]), 3), round(float(p[1]), 3), 0.0], "yaw_deg": 0.0}
        for p in sampled
    ]

    output_data = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scene": scene_rel,
        "scene_short_name": short,
        "grid_step_m": args.grid_step,
        "displacement_threshold_m": args.displacement_threshold,
        "warmup_steps": args.warmup_steps,
        "num_candidates_tested": int(total_candidates),
        "num_valid": int(len(valid_arr)),
        "num_output": int(len(spawn_list)),
        "spawn_points": spawn_list,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"spawn_points_{short}.yaml"
    with output_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(output_data, f, sort_keys=False, default_flow_style=False)

    print(f"[spawn_gen] ✓ Wrote {len(spawn_list)} spawn points → {output_path}")
    return spawn_list


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # Resolve short names to full relative paths
    scenes = [resolve_scene(s) for s in args.scene]

    # Validate early (before starting Isaac Sim)
    unknown = [s for s in scenes if s not in KNOWN_SCENES.values() and not s.endswith(".usd")]
    if unknown:
        print(f"[spawn_gen] ERROR: Unrecognised scene(s): {unknown}")
        print(f"[spawn_gen] Valid short names: {list(KNOWN_SCENES.keys())}")
        sys.exit(1)

    print(f"[spawn_gen] Will probe {len(scenes)} scene(s):")
    for s in scenes:
        print(f"  • {s}")

    # SimulationApp MUST be constructed before any isaacsim.* import.
    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": bool(args.headless)})

    # ---- Isaac imports after app init ----
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation
    from isaacsim.core.utils.stage import (
        add_reference_to_stage,
        get_current_stage,
        is_stage_loading,
        open_stage,
    )
    from isaacsim.storage.native import get_assets_root_path
    from pxr import Usd, UsdGeom

    assets_root_path = get_assets_root_path()
    if not assets_root_path:
        simulation_app.close(wait_for_replicator=False)
        raise RuntimeError("Could not resolve Isaac Sim assets root path")

    assets_root = Path(assets_root_path)
    robot_rel = "Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd"
    robot_path = assets_root / robot_rel
    if not robot_path.exists():
        simulation_app.close(wait_for_replicator=False)
        raise FileNotFoundError(f"Robot USD not found: {robot_path}")

    # ---- Process each scene ----
    results: dict[str, int] = {}
    for scene_rel in scenes:
        spawn_list = probe_scene(
            scene_rel=scene_rel,
            robot_path=robot_path,
            assets_root=assets_root,
            args=args,
            open_stage=open_stage,
            is_stage_loading=is_stage_loading,
            add_reference_to_stage=add_reference_to_stage,
            get_current_stage=get_current_stage,
            simulation_app=simulation_app,
            World=World,
            Articulation=Articulation,
            UsdGeom=UsdGeom,
            Usd=Usd,
        )
        results[scene_short_name(scene_rel)] = len(spawn_list)

    simulation_app.close(wait_for_replicator=False)

    # ---- Summary ----
    print("\n[spawn_gen] ══════════════════════════════════════════")
    print("[spawn_gen] Summary")
    print("[spawn_gen] ══════════════════════════════════════════")
    for name, count in results.items():
        status = f"{count} spawn points" if count > 0 else "FAILED (0 points)"
        print(f"  {name:30s}  {status}")
    print(
        f"\n[spawn_gen] Output files are in: {Path(args.output_dir).resolve()}"
    )
    print(
        "[spawn_gen] To use a scene in generate_dataset_v0.py, pass:\n"
        "  --scene-rel <scene_rel>  (and make sure the matching spawn_points_<name>.yaml exists)"
    )


if __name__ == "__main__":
    main()
