import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize or export LiDAR frame sequences."
    )
    parser.add_argument(
        "--exp-dir",
        type=Path,
        required=True,
        help="Path to experiment directory (e.g. MiniVLA/data/exp_XXXX).",
    )
    parser.add_argument(
        "--lidar-subdir",
        type=str,
        default="lidar",
        help="LiDAR folder name inside exp-dir.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="Playback FPS.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="Optional deterministic subsample cap after frame accumulation.",
    )
    parser.add_argument(
        "--accumulate-frames",
        type=int,
        default=6,
        help="Number of consecutive frames to merge for smoother LiDAR sweeps.",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=0.0,
        help="Optional voxel size (meters) for downsampling merged points.",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=2.0,
        help="Point size in the Open3D renderer.",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Initial frame index.",
    )
    parser.add_argument(
        "--save-projection-dir",
        type=Path,
        default=None,
        help="Optional output directory to save top-down LiDAR projection PNGs.",
    )
    parser.add_argument(
        "--projection-size",
        type=int,
        default=900,
        help="Output image size (pixels) for saved top-down projections.",
    )
    parser.add_argument(
        "--xy-limit",
        type=float,
        default=None,
        help="Top-down half-range in meters. If omitted, estimated from data.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Disable interactive Open3D viewer.",
    )
    return parser.parse_args()


def _require_open3d():
    try:
        import open3d as o3d
    except Exception as exc:
        raise ImportError(
            "open3d is required for interactive LiDAR viewing or voxel downsampling. "
            "Install it with: pip install open3d"
        ) from exc
    return o3d


def list_lidar_frames(lidar_dir):
    frames = sorted(lidar_dir.glob("*.npy"))
    if not frames:
        raise FileNotFoundError(f"No LiDAR .npy frames found in {lidar_dir}")
    return frames


def load_points(frame_path):
    points = np.load(frame_path).astype(np.float32, copy=False)
    if points.size == 0:
        return np.empty((0, 3), dtype=np.float32)

    points = np.asarray(points, dtype=np.float32)
    if points.ndim == 1:
        if points.size % 3 != 0:
            return np.empty((0, 3), dtype=np.float32)
        points = points.reshape(-1, 3)
    else:
        points = points.reshape(-1, points.shape[-1])
        if points.shape[-1] < 3:
            return np.empty((0, 3), dtype=np.float32)
        points = points[:, :3]

    finite_mask = np.isfinite(points).all(axis=1)
    points = points[finite_mask]
    return points


def colorize_by_height(points):
    if points.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64)

    z = points[:, 2]
    z_min = float(np.min(z))
    z_max = float(np.max(z))
    if abs(z_max - z_min) < 1e-6:
        normalized = np.zeros_like(z)
    else:
        normalized = (z - z_min) / (z_max - z_min)

    colors = np.zeros((points.shape[0], 3), dtype=np.float64)
    colors[:, 0] = normalized
    colors[:, 1] = 1.0 - normalized
    colors[:, 2] = 0.5
    return colors


def merge_point_history(point_history):
    if not point_history:
        return np.empty((0, 3), dtype=np.float32)
    if len(point_history) == 1:
        return point_history[0]
    return np.concatenate(point_history, axis=0)


def deterministic_subsample(points, max_points):
    if max_points is None or max_points <= 0 or points.shape[0] <= max_points:
        return points
    if max_points == 1:
        return points[:1]
    idx = np.linspace(0, points.shape[0] - 1, num=max_points, dtype=np.int64)
    return points[idx]


def voxel_downsample(points, voxel_size):
    if voxel_size <= 0.0 or points.shape[0] == 0:
        return points
    o3d = _require_open3d()
    tmp_pcd = o3d.geometry.PointCloud()
    tmp_pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64, copy=False))
    downsampled = tmp_pcd.voxel_down_sample(voxel_size=float(voxel_size))
    if len(downsampled.points) == 0:
        return np.empty((0, 3), dtype=np.float32)
    return np.asarray(downsampled.points, dtype=np.float32)


def process_points(point_history, voxel_size, max_points):
    points = merge_point_history(point_history)
    points = voxel_downsample(points, voxel_size)
    points = deterministic_subsample(points, max_points)
    return points


def estimate_xy_limit(frame_paths, percentile=99.0):
    sample_count = min(32, len(frame_paths))
    sample_indices = np.linspace(
        0, len(frame_paths) - 1, num=sample_count, dtype=np.int64
    )
    sample_radii = []

    for idx in sample_indices:
        points = load_points(frame_paths[int(idx)])
        if points.size == 0:
            continue
        radial = np.linalg.norm(points[:, :2], axis=1)
        if radial.size == 0:
            continue
        sample_radii.append(float(np.percentile(radial, percentile)))

    if not sample_radii:
        return 10.0
    return max(1.0, float(np.median(sample_radii)))


def render_topdown_projection(points, image_size, xy_limit):
    rgba = np.zeros((image_size, image_size, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255

    mid = image_size // 2
    rgba[mid : mid + 1, :, :3] = 40
    rgba[:, mid : mid + 1, :3] = 40

    if points.shape[0] == 0:
        return rgba

    scale = (image_size - 1) / (2.0 * xy_limit)
    x = points[:, 0]
    y = points[:, 1]
    u = np.floor((x + xy_limit) * scale).astype(np.int32)
    v = np.floor((xy_limit - y) * scale).astype(np.int32)

    valid_mask = (
        (u >= 0) & (u < image_size) & (v >= 0) & (v < image_size)
    )
    if not np.any(valid_mask):
        return rgba

    u = u[valid_mask]
    v = v[valid_mask]
    colors = (colorize_by_height(points[valid_mask]) * 255.0).astype(np.uint8)
    rgba[v, u, :3] = colors
    return rgba


def annotate_projection(image_rgba, label):
    img = Image.fromarray(image_rgba, mode="RGBA")
    draw = ImageDraw.Draw(img, mode="RGBA")
    box_w = max(260, 8 * len(label) + 12)
    draw.rectangle([(0, 0), (box_w, 22)], fill=(0, 0, 0, 150))
    draw.text((6, 4), label, fill=(255, 255, 255, 255))
    return np.asarray(img, dtype=np.uint8)


def save_projection_frames(
    frame_paths,
    output_dir,
    voxel_size,
    max_points,
    accumulate_frames,
    projection_size,
    xy_limit=None,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    if xy_limit is None:
        xy_limit = estimate_xy_limit(frame_paths)

    point_history = deque(maxlen=accumulate_frames)
    for frame_idx, frame_path in enumerate(frame_paths):
        point_history.append(load_points(frame_path))
        points = process_points(
            point_history=point_history,
            voxel_size=voxel_size,
            max_points=max_points,
        )

        projection = render_topdown_projection(
            points=points,
            image_size=projection_size,
            xy_limit=xy_limit,
        )
        label = (
            f"LiDAR {frame_idx + 1}/{len(frame_paths)}: {frame_path.name} "
            f"| points={points.shape[0]} | +/-{xy_limit:.1f}m"
        )
        projection = annotate_projection(projection, label=label)
        out_path = output_dir / f"{frame_path.stem}.png"
        Image.fromarray(projection, mode="RGBA").save(out_path)

        if (frame_idx + 1) % 50 == 0 or frame_idx + 1 == len(frame_paths):
            print(
                f"Saved LiDAR projections: {frame_idx + 1}/{len(frame_paths)}",
                flush=True,
            )

    print(
        f"Saved {len(frame_paths)} LiDAR projection frames to {output_dir}",
        flush=True,
    )


def interactive_playback(
    exp_dir,
    frame_paths,
    fps,
    max_points,
    accumulate_frames,
    voxel_size,
    point_size,
    start_frame=0,
):
    o3d = _require_open3d()

    frame_idx = max(0, min(start_frame, len(frame_paths) - 1))

    pcd = o3d.geometry.PointCloud()
    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=1.0, origin=[0, 0, 0]
    )

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name="MiniVLA LiDAR Viewer", width=1280, height=800)
    vis.add_geometry(pcd)
    vis.add_geometry(axis)

    render_opt = vis.get_render_option()
    render_opt.background_color = np.array([0.05, 0.05, 0.05])
    render_opt.point_size = point_size

    state = {"paused": False, "step": 0, "quit": False}

    def on_space(_):
        state["paused"] = not state["paused"]
        return False

    def on_right(_):
        state["step"] = 1
        return False

    def on_left(_):
        state["step"] = -1
        return False

    def on_quit(_):
        state["quit"] = True
        return False

    vis.register_key_callback(ord(" "), on_space)
    vis.register_key_callback(262, on_right)  # right arrow
    vis.register_key_callback(263, on_left)  # left arrow
    vis.register_key_callback(ord("D"), on_right)
    vis.register_key_callback(ord("A"), on_left)
    vis.register_key_callback(ord("Q"), on_quit)
    vis.register_key_callback(ord("q"), on_quit)
    vis.register_key_callback(256, on_quit)  # escape

    print(f"Experiment: {exp_dir}")
    print(f"LiDAR frames: {len(frame_paths)}")
    print(
        f"Viewer options: accumulate_frames={accumulate_frames}, "
        f"voxel_size={voxel_size}, max_points={max_points}"
    )
    print("Controls: [space] pause/resume, [left]/[right] step, [q]/[esc] quit.")

    frame_period = 1.0 / fps
    point_history = deque(maxlen=accumulate_frames)
    cached_points = np.empty((0, 3), dtype=np.float32)
    previous_frame_idx = None

    while not state["quit"]:
        loop_start = time.perf_counter()

        frame_changed = previous_frame_idx != frame_idx
        if frame_changed:
            expected_next = None
            if previous_frame_idx is not None:
                expected_next = (previous_frame_idx + 1) % len(frame_paths)
            if expected_next is None or frame_idx != expected_next:
                point_history.clear()

            point_history.append(load_points(frame_paths[frame_idx]))
            cached_points = process_points(
                point_history=point_history,
                voxel_size=voxel_size,
                max_points=max_points,
            )

            pcd.points = o3d.utility.Vector3dVector(
                cached_points.astype(np.float64, copy=False)
            )
            pcd.colors = o3d.utility.Vector3dVector(colorize_by_height(cached_points))
            vis.update_geometry(pcd)
            previous_frame_idx = frame_idx

        if not vis.poll_events():
            break
        vis.update_renderer()

        if state["paused"]:
            if state["step"] != 0:
                frame_idx = (frame_idx + state["step"]) % len(frame_paths)
                state["step"] = 0
            else:
                time.sleep(0.03)
            continue

        frame_idx = (frame_idx + 1) % len(frame_paths)
        elapsed = time.perf_counter() - loop_start
        sleep_s = frame_period - elapsed
        if sleep_s > 0:
            time.sleep(sleep_s)

    vis.destroy_window()


def main():
    args = parse_args()
    if args.fps <= 0:
        raise ValueError("--fps must be > 0.")
    if args.accumulate_frames <= 0:
        raise ValueError("--accumulate-frames must be > 0.")
    if args.voxel_size < 0:
        raise ValueError("--voxel-size must be >= 0.")
    if args.projection_size <= 0:
        raise ValueError("--projection-size must be > 0.")
    if args.xy_limit is not None and args.xy_limit <= 0:
        raise ValueError("--xy-limit must be > 0.")
    if args.no_show and args.save_projection_dir is None:
        raise ValueError("With --no-show, you must also set --save-projection-dir.")

    exp_dir = args.exp_dir.resolve()
    lidar_dir = exp_dir / args.lidar_subdir
    if not lidar_dir.is_dir():
        raise FileNotFoundError(f"LiDAR directory not found: {lidar_dir}")

    frame_paths = list_lidar_frames(lidar_dir)

    print(f"Experiment: {exp_dir}")
    print(f"LiDAR frames: {len(frame_paths)}")
    print(
        f"Common options: accumulate_frames={args.accumulate_frames}, "
        f"voxel_size={args.voxel_size}, max_points={args.max_points}"
    )

    if args.save_projection_dir is not None:
        start_frame = max(0, min(args.start_frame, len(frame_paths) - 1))
        frame_paths_for_save = frame_paths[start_frame:]
        save_projection_frames(
            frame_paths=frame_paths_for_save,
            output_dir=args.save_projection_dir.resolve(),
            voxel_size=args.voxel_size,
            max_points=args.max_points,
            accumulate_frames=args.accumulate_frames,
            projection_size=args.projection_size,
            xy_limit=args.xy_limit,
        )

    if not args.no_show:
        interactive_playback(
            exp_dir=exp_dir,
            frame_paths=frame_paths,
            fps=args.fps,
            max_points=args.max_points,
            accumulate_frames=args.accumulate_frames,
            voxel_size=args.voxel_size,
            point_size=args.point_size,
            start_frame=args.start_frame,
        )


if __name__ == "__main__":
    main()
