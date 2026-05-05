import argparse
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize stacked RGBA camera frames from an experiment directory."
    )
    parser.add_argument(
        "--exp-dir",
        type=Path,
        required=True,
        help="Path to experiment directory (e.g. MiniVLA/data/exp_XXXX).",
    )
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=None,
        help="Optional camera folder names under exp-dir (e.g. rgb_front rgb_left).",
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
        "--save-stacked-dir",
        type=Path,
        default=None,
        help="Optional output directory to save stacked RGBA frames as PNGs.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Disable interactive display (useful with --save-stacked-dir).",
    )
    return parser.parse_args()


def discover_camera_dirs(exp_dir, selected_cameras=None):
    if selected_cameras:
        camera_dirs = [exp_dir / camera_name for camera_name in selected_cameras]
        missing = [str(path) for path in camera_dirs if not path.is_dir()]
        if missing:
            raise FileNotFoundError(f"Camera directories not found: {missing}")
        return camera_dirs

    discovered = [path for path in exp_dir.iterdir() if path.is_dir() and path.name.startswith("rgb_")]
    if not discovered:
        raise FileNotFoundError(f"No camera folders matching rgb_* found in {exp_dir}")

    preferred_order = ["rgb_front", "rgb_left", "rgb_right", "rgb_back"]
    by_name = {path.name: path for path in discovered}
    ordered = [by_name[name] for name in preferred_order if name in by_name]
    ordered.extend(path for path in sorted(discovered) if path.name not in preferred_order)
    return ordered


def collect_common_frame_names(camera_dirs):
    frame_sets = []
    for camera_dir in camera_dirs:
        frames = {path.name for path in camera_dir.glob("*.png")}
        if not frames:
            raise FileNotFoundError(f"No PNG frames found in {camera_dir}")
        frame_sets.append(frames)

    common_frames = sorted(set.intersection(*frame_sets))
    if not common_frames:
        raise RuntimeError("No common frame names across selected camera directories.")
    return common_frames


def ensure_rgba(image_path, target_size):
    with Image.open(image_path) as image:
        rgba = image.convert("RGBA")
        if rgba.size != target_size:
            rgba = rgba.resize(target_size, Image.BILINEAR)
        return np.asarray(rgba, dtype=np.uint8)


def annotate_with_label(image_rgba, label):
    img = Image.fromarray(image_rgba, mode="RGBA")
    draw = ImageDraw.Draw(img, mode="RGBA")
    box_w = max(80, 8 * len(label) + 12)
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


def build_stacked_frame(exp_dir, camera_dirs, frame_name, target_size):
    labeled_images = []
    for camera_dir in camera_dirs:
        image_path = exp_dir / camera_dir.name / frame_name
        rgba = ensure_rgba(image_path, target_size=target_size)
        labeled_images.append(annotate_with_label(rgba, camera_dir.name))
    return stack_rgba(labeled_images)


def save_stacked_frames(exp_dir, camera_dirs, frame_names, target_size, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for frame_name in frame_names:
        stacked = build_stacked_frame(
            exp_dir=exp_dir,
            camera_dirs=camera_dirs,
            frame_name=frame_name,
            target_size=target_size,
        )
        out_path = output_dir / frame_name
        Image.fromarray(stacked, mode="RGBA").save(out_path)
    print(f"Saved {len(frame_names)} stacked frames to {output_dir}")


def interactive_playback(exp_dir, camera_dirs, frame_names, target_size, fps):
    if fps <= 0:
        raise ValueError("--fps must be > 0.")

    state = {"paused": False, "step": 0, "quit": False}

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis("off")

    first_frame = build_stacked_frame(
        exp_dir=exp_dir,
        camera_dirs=camera_dirs,
        frame_name=frame_names[0],
        target_size=target_size,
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
            camera_dirs=camera_dirs,
            frame_name=frame_name,
            target_size=target_size,
        )
        image_artist.set_data(stacked)
        ax.set_title(
            f"Stacked RGBA Frame {frame_idx + 1}/{len(frame_names)}: {frame_name}",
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


def main():
    args = parse_args()
    exp_dir = args.exp_dir.resolve()
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    camera_dirs = discover_camera_dirs(exp_dir, selected_cameras=args.cameras)
    frame_names = collect_common_frame_names(camera_dirs)
    if args.max_frames is not None:
        frame_names = frame_names[: args.max_frames]

    sample_path = camera_dirs[0] / frame_names[0]
    with Image.open(sample_path) as sample_image:
        target_size = sample_image.convert("RGBA").size

    print(f"Experiment: {exp_dir}")
    print(f"Cameras: {[path.name for path in camera_dirs]}")
    print(f"Frames: {len(frame_names)}")

    if args.save_stacked_dir is not None:
        save_stacked_frames(
            exp_dir=exp_dir,
            camera_dirs=camera_dirs,
            frame_names=frame_names,
            target_size=target_size,
            output_dir=args.save_stacked_dir.resolve(),
        )

    if not args.no_show:
        interactive_playback(
            exp_dir=exp_dir,
            camera_dirs=camera_dirs,
            frame_names=frame_names,
            target_size=target_size,
            fps=args.fps,
        )


if __name__ == "__main__":
    main()
