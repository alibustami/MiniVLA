import argparse
import json
from collections import deque
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mini_vla.visualize import camera as camera_vis
from mini_vla.visualize import depth as depth_vis
from mini_vla.visualize import lidar as lidar_vis

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate camera, depth, and LiDAR visualization outputs "
            "for one MiniVLA experiment directory."
        )
    )
    parser.add_argument(
        "dataset_path",
        type=Path,
        help="Path to dataset directory (e.g. data/exp_20260307_035334).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output root directory. "
            "Default: <dataset_path>/visualizer_output."
        ),
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on processed frames for each modality.",
    )
    parser.add_argument(
        "--video-fps",
        type=float,
        default=10.0,
        help="Output MP4 FPS.",
    )
    parser.add_argument(
        "--depth-min",
        type=float,
        default=0.0,
        help="Lower depth clipping bound for color mapping (meters).",
    )
    parser.add_argument(
        "--depth-max",
        type=float,
        default=None,
        help=(
            "Upper depth clipping bound for color mapping (meters). "
            "If omitted, estimated from data."
        ),
    )
    parser.add_argument(
        "--depth-auto-percentile",
        type=float,
        default=99.0,
        help="Percentile used when estimating --depth-max automatically.",
    )
    parser.add_argument(
        "--depth-colormap",
        type=str,
        default="turbo",
        help="Matplotlib colormap name for depth rendering.",
    )
    parser.add_argument(
        "--lidar-subdir",
        type=str,
        default="lidar",
        help="LiDAR subdirectory name inside the dataset.",
    )
    parser.add_argument(
        "--lidar-max-points",
        type=int,
        default=None,
        help="Optional deterministic subsample cap per LiDAR frame.",
    )
    parser.add_argument(
        "--lidar-accumulate-frames",
        type=int,
        default=6,
        help="Number of LiDAR frames to merge for each projection frame.",
    )
    parser.add_argument(
        "--lidar-voxel-size",
        type=float,
        default=0.0,
        help="Optional voxel size (meters) for LiDAR downsampling.",
    )
    parser.add_argument(
        "--lidar-projection-size",
        type=int,
        default=900,
        help="Projection image size in pixels for LiDAR outputs.",
    )
    parser.add_argument(
        "--lidar-xy-limit",
        type=float,
        default=None,
        help="Optional fixed XY half-range in meters for LiDAR projection.",
    )
    parser.add_argument(
        "--lidar-view-elev",
        type=float,
        default=30.0,
        help="LiDAR 3D camera elevation angle in degrees.",
    )
    parser.add_argument(
        "--lidar-view-azim",
        type=float,
        default=-45.0,
        help="LiDAR 3D camera azimuth angle in degrees.",
    )
    return parser.parse_args()


def maybe_limit(items, max_frames):
    if max_frames is None:
        return items
    return items[:max_frames]


def rgba_to_bgr(frame):
    if frame.ndim != 3:
        raise ValueError(f"Expected HxWxC frame, got shape {frame.shape}")
    if frame.shape[2] == 4:
        rgb = cv2.cvtColor(frame, cv2.COLOR_RGBA2RGB)
    elif frame.shape[2] == 3:
        rgb = frame
    else:
        raise ValueError(f"Expected 3 or 4 channels, got shape {frame.shape}")
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def open_video_writer(output_path, frame_size, fps):
    width, height = frame_size
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(
            f"Failed to create video writer for {output_path}. "
            "Ensure OpenCV MP4 codecs are available."
        )
    return writer


def process_camera(exp_dir, output_root, max_frames, video_fps):
    camera_dirs = camera_vis.discover_camera_dirs(exp_dir)
    frame_names = camera_vis.collect_common_frame_names(camera_dirs)
    frame_names = maybe_limit(frame_names, max_frames)
    if not frame_names:
        raise RuntimeError("No RGB frames selected for camera visualization.")

    sample_path = camera_dirs[0] / frame_names[0]
    with Image.open(sample_path) as sample_image:
        target_size = sample_image.convert("RGBA").size

    first_stacked = camera_vis.build_stacked_frame(
        exp_dir=exp_dir,
        camera_dirs=camera_dirs,
        frame_name=frame_names[0],
        target_size=target_size,
    )
    frame_height, frame_width = first_stacked.shape[:2]
    video_path = output_root / "frames_stacked.mp4"
    writer = open_video_writer(
        output_path=video_path,
        frame_size=(frame_width, frame_height),
        fps=video_fps,
    )

    try:
        for frame_name in tqdm(frame_names, desc="camera video", unit="frame"):
            stacked = camera_vis.build_stacked_frame(
                exp_dir=exp_dir,
                camera_dirs=camera_dirs,
                frame_name=frame_name,
                target_size=target_size,
            )
            writer.write(rgba_to_bgr(stacked))
    finally:
        writer.release()

    return {
        "video_path": str(video_path),
        "camera_dirs": [path.name for path in camera_dirs],
        "frames": len(frame_names),
        "fps": video_fps,
        "frame_size": [frame_width, frame_height],
    }


def process_depth(
    exp_dir,
    output_root,
    max_frames,
    depth_min,
    depth_max,
    depth_auto_percentile,
    depth_colormap,
    video_fps,
):
    depth_dirs = depth_vis.discover_depth_dirs(exp_dir)
    frame_names = depth_vis.collect_common_frame_names(depth_dirs)
    frame_names = maybe_limit(frame_names, max_frames)
    if not frame_names:
        raise RuntimeError("No depth frames selected for depth visualization.")

    sample_path = depth_dirs[0] / frame_names[0]
    target_size = depth_vis.infer_target_size(sample_path)

    if depth_max is None:
        computed_depth_max = depth_vis.estimate_depth_max(
            exp_dir=exp_dir,
            depth_dirs=depth_dirs,
            frame_names=frame_names,
            target_size=target_size,
            percentile=depth_auto_percentile,
        )
    else:
        computed_depth_max = float(depth_max)

    first_stacked = depth_vis.build_stacked_frame(
        exp_dir=exp_dir,
        depth_dirs=depth_dirs,
        frame_name=frame_names[0],
        target_size=target_size,
        depth_min=depth_min,
        depth_max=computed_depth_max,
        cmap_name=depth_colormap,
    )
    frame_height, frame_width = first_stacked.shape[:2]
    video_path = output_root / "depth_stacked.mp4"
    writer = open_video_writer(
        output_path=video_path,
        frame_size=(frame_width, frame_height),
        fps=video_fps,
    )

    try:
        for frame_name in tqdm(frame_names, desc="depth video", unit="frame"):
            stacked = depth_vis.build_stacked_frame(
                exp_dir=exp_dir,
                depth_dirs=depth_dirs,
                frame_name=frame_name,
                target_size=target_size,
                depth_min=depth_min,
                depth_max=computed_depth_max,
                cmap_name=depth_colormap,
            )
            writer.write(rgba_to_bgr(stacked))
    finally:
        writer.release()

    return {
        "video_path": str(video_path),
        "depth_dirs": [path.name for path in depth_dirs],
        "frames": len(frame_names),
        "depth_min": depth_min,
        "depth_max": computed_depth_max,
        "colormap": depth_colormap,
        "fps": video_fps,
        "frame_size": [frame_width, frame_height],
    }


def estimate_lidar_z_limits(
    frame_paths,
    voxel_size,
    max_points,
    accumulate_frames,
    lower_percentile=1.0,
    upper_percentile=99.0,
):
    if not frame_paths:
        return -1.0, 1.0

    sample_count = min(32, len(frame_paths))
    sample_indices = np.linspace(
        0, len(frame_paths) - 1, num=sample_count, dtype=np.int64
    )
    sampled_index_set = {int(idx) for idx in sample_indices}
    point_history = deque(maxlen=accumulate_frames)
    z_values = []

    for frame_idx, frame_path in enumerate(frame_paths):
        point_history.append(lidar_vis.load_points(frame_path))
        if frame_idx not in sampled_index_set:
            continue

        points = lidar_vis.process_points(
            point_history=point_history,
            voxel_size=voxel_size,
            max_points=max_points,
        )
        if points.size == 0:
            continue
        z_values.append(points[:, 2])

    if not z_values:
        return -1.0, 1.0

    z_all = np.concatenate(z_values, axis=0)
    z_min = float(np.percentile(z_all, lower_percentile))
    z_max = float(np.percentile(z_all, upper_percentile))
    if z_max <= z_min + 1e-6:
        z_center = float(np.mean(z_all))
        return z_center - 1.0, z_center + 1.0
    return z_min, z_max


def render_lidar_3d_frame(
    points,
    frame_idx,
    total_frames,
    frame_name,
    xy_limit,
    z_limits,
    frame_size,
    view_elev,
    view_azim,
):
    width, height = frame_size
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")

    ax.set_xlim(-xy_limit, xy_limit)
    ax.set_ylim(-xy_limit, xy_limit)
    ax.set_zlim(z_limits[0], z_limits[1])
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(f"LiDAR {frame_idx + 1}/{total_frames}: {frame_name}")
    ax.view_init(elev=view_elev, azim=view_azim)

    if points.shape[0] > 0:
        colors = lidar_vis.colorize_by_height(points)
        ax.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            c=colors,
            s=1.0,
            linewidths=0.0,
            depthshade=False,
        )

    fig.tight_layout()
    fig.canvas.draw()

    # Matplotlib >=3.10 dropped tostring_rgb() on FigureCanvasAgg.
    # Use the RGBA buffer and strip alpha for robust compatibility.
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    rgb = np.ascontiguousarray(rgba[:, :, :3])
    plt.close(fig)
    return rgb


def process_lidar(
    exp_dir,
    output_root,
    max_frames,
    video_fps,
    lidar_subdir,
    lidar_max_points,
    lidar_accumulate_frames,
    lidar_voxel_size,
    lidar_projection_size,
    lidar_xy_limit,
    lidar_view_elev,
    lidar_view_azim,
):
    lidar_dir = exp_dir / lidar_subdir
    if not lidar_dir.is_dir():
        raise FileNotFoundError(f"LiDAR directory not found: {lidar_dir}")

    frame_paths = lidar_vis.list_lidar_frames(lidar_dir)
    frame_paths = maybe_limit(frame_paths, max_frames)
    if not frame_paths:
        raise RuntimeError("No LiDAR frames selected for LiDAR visualization.")

    xy_limit = (
        float(lidar_xy_limit)
        if lidar_xy_limit is not None
        else lidar_vis.estimate_xy_limit(frame_paths)
    )
    z_limits = estimate_lidar_z_limits(
        frame_paths=frame_paths,
        voxel_size=lidar_voxel_size,
        max_points=lidar_max_points,
        accumulate_frames=lidar_accumulate_frames,
    )

    frame_size = (int(lidar_projection_size), int(lidar_projection_size))
    video_path = output_root / "lidar_pointcloud.mp4"
    writer = open_video_writer(
        output_path=video_path,
        frame_size=frame_size,
        fps=video_fps,
    )

    point_history = deque(maxlen=lidar_accumulate_frames)
    try:
        for frame_idx, frame_path in enumerate(
            tqdm(frame_paths, desc="lidar video", unit="frame")
        ):
            point_history.append(lidar_vis.load_points(frame_path))
            points = lidar_vis.process_points(
                point_history=point_history,
                voxel_size=lidar_voxel_size,
                max_points=lidar_max_points,
            )
            rgb = render_lidar_3d_frame(
                points=points,
                frame_idx=frame_idx,
                total_frames=len(frame_paths),
                frame_name=frame_path.name,
                xy_limit=xy_limit,
                z_limits=z_limits,
                frame_size=frame_size,
                view_elev=lidar_view_elev,
                view_azim=lidar_view_azim,
            )
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()

    return {
        "video_path": str(video_path),
        "lidar_dir": lidar_subdir,
        "frames": len(frame_paths),
        "accumulate_frames": lidar_accumulate_frames,
        "voxel_size": lidar_voxel_size,
        "max_points": lidar_max_points,
        "frame_size": [frame_size[0], frame_size[1]],
        "xy_limit": xy_limit,
        "z_limits": [z_limits[0], z_limits[1]],
        "fps": video_fps,
        "view_elev": lidar_view_elev,
        "view_azim": lidar_view_azim,
    }


def main():
    args = parse_args()
    exp_dir = args.dataset_path.resolve()
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {exp_dir}")
    if args.max_frames is not None and args.max_frames <= 0:
        raise ValueError("--max-frames must be > 0.")
    if args.video_fps <= 0:
        raise ValueError("--video-fps must be > 0.")
    if args.depth_min < 0.0:
        raise ValueError("--depth-min must be >= 0.")
    if not (0.0 < args.depth_auto_percentile <= 100.0):
        raise ValueError("--depth-auto-percentile must be in (0, 100].")
    if args.depth_max is not None and args.depth_max <= args.depth_min:
        raise ValueError("--depth-max must be greater than --depth-min.")
    if args.lidar_accumulate_frames <= 0:
        raise ValueError("--lidar-accumulate-frames must be > 0.")
    if args.lidar_voxel_size < 0:
        raise ValueError("--lidar-voxel-size must be >= 0.")
    if args.lidar_projection_size <= 0:
        raise ValueError("--lidar-projection-size must be > 0.")
    if args.lidar_xy_limit is not None and args.lidar_xy_limit <= 0:
        raise ValueError("--lidar-xy-limit must be > 0.")

    if args.output_dir is None:
        output_root = exp_dir / "visualizer_output"
    else:
        output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    print(f"Dataset: {exp_dir}")
    print(f"Output root: {output_root}")

    camera_summary = process_camera(
        exp_dir=exp_dir,
        output_root=output_root,
        max_frames=args.max_frames,
        video_fps=args.video_fps,
    )
    depth_summary = process_depth(
        exp_dir=exp_dir,
        output_root=output_root,
        max_frames=args.max_frames,
        depth_min=max(0.0, args.depth_min),
        depth_max=args.depth_max,
        depth_auto_percentile=args.depth_auto_percentile,
        depth_colormap=args.depth_colormap,
        video_fps=args.video_fps,
    )
    lidar_summary = process_lidar(
        exp_dir=exp_dir,
        output_root=output_root,
        max_frames=args.max_frames,
        video_fps=args.video_fps,
        lidar_subdir=args.lidar_subdir,
        lidar_max_points=args.lidar_max_points,
        lidar_accumulate_frames=args.lidar_accumulate_frames,
        lidar_voxel_size=args.lidar_voxel_size,
        lidar_projection_size=args.lidar_projection_size,
        lidar_xy_limit=args.lidar_xy_limit,
        lidar_view_elev=args.lidar_view_elev,
        lidar_view_azim=args.lidar_view_azim,
    )

    summary = {
        "dataset": str(exp_dir),
        "output_root": str(output_root),
        "camera": camera_summary,
        "depth": depth_summary,
        "lidar": lidar_summary,
    }
    summary_path = output_root / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Finished generating all visualization outputs.")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
