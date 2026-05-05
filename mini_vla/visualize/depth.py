import argparse
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize stacked depth frames from an experiment directory."
    )
    parser.add_argument(
        "--exp-dir",
        type=Path,
        required=True,
        help="Path to experiment directory (e.g. MiniVLA/data/exp_XXXX).",
    )
    parser.add_argument(
        "--depth-cameras",
        nargs="+",
        default=None,
        help="Optional depth folder names under exp-dir (e.g. depth_front_owl depth_left_owl).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="Playback FPS.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on number of frames to load.",
    )
    parser.add_argument(
        "--depth-min",
        type=float,
        default=0.0,
        help="Lower clipping bound for depth color mapping (meters).",
    )
    parser.add_argument(
        "--depth-max",
        type=float,
        default=None,
        help="Upper clipping bound for depth color mapping (meters). If omitted, estimated from data.",
    )
    parser.add_argument(
        "--auto-percentile",
        type=float,
        default=99.0,
        help="Percentile used when estimating --depth-max automatically.",
    )
    parser.add_argument(
        "--colormap",
        type=str,
        default="turbo",
        help="Matplotlib colormap name for depth rendering.",
    )
    parser.add_argument(
        "--save-stacked-dir",
        type=Path,
        default=None,
        help="Optional output directory to save stacked depth frames as PNGs.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Disable interactive display (useful with --save-stacked-dir).",
    )
    return parser.parse_args()


def depth_dir_rank(path):
    name = path.name.lower()
    if "front" in name:
        return 0
    if "left" in name:
        return 1
    if "right" in name:
        return 2
    if "back" in name:
        return 3
    return 4


def discover_depth_dirs(exp_dir, selected_depth_cameras=None):
    if selected_depth_cameras:
        depth_dirs = [exp_dir / depth_name for depth_name in selected_depth_cameras]
        missing = [str(path) for path in depth_dirs if not path.is_dir()]
        if missing:
            raise FileNotFoundError(f"Depth directories not found: {missing}")
        return depth_dirs

    discovered = [
        path for path in exp_dir.iterdir() if path.is_dir() and path.name.startswith("depth_")
    ]
    if not discovered:
        raise FileNotFoundError(f"No depth folders matching depth_* found in {exp_dir}")

    return sorted(discovered, key=lambda path: (depth_dir_rank(path), path.name))


def collect_common_frame_names(depth_dirs):
    frame_sets = []
    for depth_dir in depth_dirs:
        frames = {path.name for path in depth_dir.glob("*.npy")}
        if not frames:
            raise FileNotFoundError(f"No .npy depth frames found in {depth_dir}")
        frame_sets.append(frames)

    common_frames = sorted(set.intersection(*frame_sets))
    if not common_frames:
        raise RuntimeError("No common frame names across selected depth directories.")
    return common_frames


def load_depth_array(depth_path, target_size):
    depth = np.load(depth_path)
    depth = np.asarray(depth, dtype=np.float32)

    if depth.ndim == 3 and depth.shape[-1] >= 1:
        depth = depth[:, :, 0]

    if depth.ndim != 2:
        depth = np.asarray(depth).reshape(-1)
        expected = target_size[0] * target_size[1]
        if depth.size != expected:
            raise ValueError(
                f"Unsupported depth frame shape in {depth_path}: {np.asarray(depth).shape}"
            )
        depth = depth.reshape((target_size[1], target_size[0]))

    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    depth[depth < 0.0] = 0.0

    if (depth.shape[1], depth.shape[0]) != target_size:
        depth_img = Image.fromarray(depth, mode="F")
        depth_img = depth_img.resize(target_size, Image.BILINEAR)
        depth = np.asarray(depth_img, dtype=np.float32)
    return depth


def depth_to_rgba(depth, depth_min, depth_max, cmap_name):
    if depth_max <= depth_min:
        depth_max = depth_min + 1e-3

    normalized = np.clip((depth - depth_min) / (depth_max - depth_min), 0.0, 1.0)
    rgba = plt.get_cmap(cmap_name)(normalized)
    rgba = (rgba * 255.0).astype(np.uint8)

    invalid_mask = depth <= 0.0
    rgba[invalid_mask] = np.array([0, 0, 0, 255], dtype=np.uint8)
    return rgba


def annotate_with_label(image_rgba, label):
    img = Image.fromarray(image_rgba, mode="RGBA")
    draw = ImageDraw.Draw(img, mode="RGBA")
    box_w = max(120, 8 * len(label) + 12)
    draw.rectangle([(0, 0), (box_w, 22)], fill=(0, 0, 0, 150))
    draw.text((6, 4), label, fill=(255, 255, 255, 255))
    return np.asarray(img, dtype=np.uint8)


def stack_rgba(images):
    num_images = len(images)
    cols = math.ceil(math.sqrt(num_images))
    rows = math.ceil(num_images / cols)
    height, width = images[0].shape[:2]
    stacked = np.zeros((rows * height, cols * width, 4), dtype=np.uint8)

    for idx, image_rgba in enumerate(images):
        row = idx // cols
        col = idx % cols
        y0, y1 = row * height, (row + 1) * height
        x0, x1 = col * width, (col + 1) * width
        stacked[y0:y1, x0:x1, :] = image_rgba
    return stacked


def build_stacked_frame(
    exp_dir,
    depth_dirs,
    frame_name,
    target_size,
    depth_min,
    depth_max,
    cmap_name,
):
    labeled_images = []
    for depth_dir in depth_dirs:
        depth_path = exp_dir / depth_dir.name / frame_name
        depth = load_depth_array(depth_path, target_size=target_size)
        depth_rgba = depth_to_rgba(depth, depth_min=depth_min, depth_max=depth_max, cmap_name=cmap_name)
        labeled_images.append(annotate_with_label(depth_rgba, depth_dir.name))
    return stack_rgba(labeled_images)


def save_stacked_frames(
    exp_dir,
    depth_dirs,
    frame_names,
    target_size,
    output_dir,
    depth_min,
    depth_max,
    cmap_name,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    for frame_name in frame_names:
        stacked = build_stacked_frame(
            exp_dir=exp_dir,
            depth_dirs=depth_dirs,
            frame_name=frame_name,
            target_size=target_size,
            depth_min=depth_min,
            depth_max=depth_max,
            cmap_name=cmap_name,
        )
        out_path = output_dir / frame_name.replace(".npy", ".png")
        Image.fromarray(stacked, mode="RGBA").save(out_path)
    print(f"Saved {len(frame_names)} stacked frames to {output_dir}")


def interactive_playback(
    exp_dir,
    depth_dirs,
    frame_names,
    target_size,
    fps,
    depth_min,
    depth_max,
    cmap_name,
):
    if fps <= 0:
        raise ValueError("--fps must be > 0.")

    state = {"paused": False, "step": 0, "quit": False}

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis("off")

    first_frame = build_stacked_frame(
        exp_dir=exp_dir,
        depth_dirs=depth_dirs,
        frame_name=frame_names[0],
        target_size=target_size,
        depth_min=depth_min,
        depth_max=depth_max,
        cmap_name=cmap_name,
    )
    image_artist = ax.imshow(first_frame)

    def on_key(event):
        if event.key == " ":
            state["paused"] = not state["paused"]
        elif event.key == "right":
            state["step"] = 1
        elif event.key == "left":
            state["step"] = -1
        elif event.key in ("q", "escape"):
            state["quit"] = True
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    print("Controls: [space] pause/resume, [left]/[right] step, [q]/[esc] quit.")

    frame_idx = 0
    frame_period = 1.0 / fps
    while plt.fignum_exists(fig.number) and not state["quit"]:
        loop_start = time.perf_counter()
        frame_name = frame_names[frame_idx]
        stacked = build_stacked_frame(
            exp_dir=exp_dir,
            depth_dirs=depth_dirs,
            frame_name=frame_name,
            target_size=target_size,
            depth_min=depth_min,
            depth_max=depth_max,
            cmap_name=cmap_name,
        )
        image_artist.set_data(stacked)
        ax.set_title(
            (
                f"Stacked Depth Frame {frame_idx + 1}/{len(frame_names)}: {frame_name} "
                f"(range {depth_min:.2f}m - {depth_max:.2f}m)"
            ),
            fontsize=11,
        )
        fig.canvas.draw_idle()

        plt.pause(0.001)

        if state["paused"]:
            if state["step"] != 0:
                frame_idx = (frame_idx + state["step"]) % len(frame_names)
                state["step"] = 0
            else:
                plt.pause(0.03)
            continue

        frame_idx = (frame_idx + 1) % len(frame_names)
        elapsed = time.perf_counter() - loop_start
        sleep_s = frame_period - elapsed
        if sleep_s > 0:
            plt.pause(sleep_s)


def estimate_depth_max(exp_dir, depth_dirs, frame_names, target_size, percentile):
    percentile_values = []
    sample_count = min(32, len(frame_names))
    sample_indices = np.linspace(0, len(frame_names) - 1, num=sample_count, dtype=np.int64)
    for frame_idx in sample_indices:
        frame_name = frame_names[int(frame_idx)]
        for depth_dir in depth_dirs:
            depth_path = exp_dir / depth_dir.name / frame_name
            depth = load_depth_array(depth_path, target_size=target_size)
            valid = depth[depth > 0.0]
            if valid.size == 0:
                continue
            percentile_values.append(float(np.percentile(valid, percentile)))

    if not percentile_values:
        return 1.0
    return max(1e-3, float(np.median(percentile_values)))


def infer_target_size(depth_path):
    depth = np.load(depth_path)
    depth = np.asarray(depth)
    if depth.ndim == 3 and depth.shape[-1] >= 1:
        depth = depth[:, :, 0]
    if depth.ndim != 2:
        raise ValueError(f"Could not infer depth image size from {depth_path}: shape={depth.shape}")
    return (int(depth.shape[1]), int(depth.shape[0]))


def main():
    args = parse_args()
    exp_dir = args.exp_dir.resolve()
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")
    if not (0.0 < args.auto_percentile <= 100.0):
        raise ValueError("--auto-percentile must be in (0, 100].")

    depth_dirs = discover_depth_dirs(exp_dir, selected_depth_cameras=args.depth_cameras)
    frame_names = collect_common_frame_names(depth_dirs)
    if args.max_frames is not None:
        frame_names = frame_names[: args.max_frames]
    if not frame_names:
        raise RuntimeError("No depth frames selected after applying --max-frames.")

    sample_path = depth_dirs[0] / frame_names[0]
    target_size = infer_target_size(sample_path)

    depth_min = max(0.0, args.depth_min)
    if args.depth_max is None:
        depth_max = estimate_depth_max(
            exp_dir=exp_dir,
            depth_dirs=depth_dirs,
            frame_names=frame_names,
            target_size=target_size,
            percentile=args.auto_percentile,
        )
    else:
        depth_max = float(args.depth_max)
    if depth_max <= depth_min:
        raise ValueError("--depth-max must be greater than --depth-min.")

    print(f"Experiment: {exp_dir}")
    print(f"Depth folders: {[path.name for path in depth_dirs]}")
    print(f"Frames: {len(frame_names)}")
    print(f"Depth range for colormap: min={depth_min:.3f}m, max={depth_max:.3f}m")
    print(f"Colormap: {args.colormap}")

    if args.save_stacked_dir is not None:
        save_stacked_frames(
            exp_dir=exp_dir,
            depth_dirs=depth_dirs,
            frame_names=frame_names,
            target_size=target_size,
            output_dir=args.save_stacked_dir.resolve(),
            depth_min=depth_min,
            depth_max=depth_max,
            cmap_name=args.colormap,
        )

    if not args.no_show:
        interactive_playback(
            exp_dir=exp_dir,
            depth_dirs=depth_dirs,
            frame_names=frame_names,
            target_size=target_size,
            fps=args.fps,
            depth_min=depth_min,
            depth_max=depth_max,
            cmap_name=args.colormap,
        )


if __name__ == "__main__":
    main()
