import os
import sys
import gc
import time
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True, "enable_motion_bvh": True})

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

from pxr import Usd, UsdGeom
import carb

server_check = carb.settings.get_settings().get_as_string(
    "/persistent/isaac/asset_root/default"
)
print(server_check)

# import omni.timeline
from isaacsim.core.api import World
from isaacsim.core.prims import Articulation
from isaacsim.core.utils.stage import (
    add_reference_to_stage,
    get_current_stage,
    get_stage_units,
    is_stage_loading,
    open_stage,
)
from isaacsim.storage.native import get_assets_root_path
from isaacsim.sensors.camera import Camera
from isaacsim.sensors.physics import IMUSensor
from isaacsim.sensors.rtx import LidarRtx
# from pxr import UsdPhysics
from mini_vla.config import load_config
from mini_vla.utils import get_articulation_dof_names, get_requested_sensor_paths, resolve_lidar_prim_path

SENSORS_CONFIG = load_config("sensors_config.yaml")

# ---------------------------------------------------------------------------
# Run Configuration (edit here)
# ---------------------------------------------------------------------------
# Robot spawn/config
ROBOT_PRIM_PATH = "/World/nova_carter"
# If None, defaults to Path(ROBOT_PRIM_PATH).name
ROBOT_ARTICULATION_NAME = None

# Camera output resolution override:
#   None -> keep sensor's default USD resolution
#   int  -> square resolution, e.g. 640 => (640, 640)
#   tuple/list of 2 ints -> (width, height)
CAMERA_RESOLUTION = (640, 640)  # e.g. (640, 640) or (1280, 1280)

# Rollout control
NUM_FRAMES = 300
WHEEL_ANGULAR_VELOCITY = 5.0  # radians per second

# Dataset metadata/output
# EXPERIMENT_ID = None => auto timestamp id
EXPERIMENT_ID = None
INSTRUCTION_TEXT = ""
TARGET_ID = ""
SEED = None
SUCCESS = None  # None, True, or False

def get_robot_cameras_and_sensors(stage, robot_prim_path="/World/Robot"):
    """Return camera and sensor prims under <robot>/chassis_link/sensors.

    The return format is:
    {
        "sensor_root": "<robot_prim_path>/chassis_link/sensors",
        "sensor_groups": [direct childre nn under sensor_root],
        "cameras": [camera_prim_paths...],
        "sensors_by_type": {sensor_type_name: [sensor_prim_paths...]},
        "all_sensors": [all_non_camera_sensor_prim_paths...],
    }
    """
    sensor_root = f"{robot_prim_path}/chassis_link/sensors"
    sensors_root_prim = stage.GetPrimAtPath(sensor_root)
    if not sensors_root_prim.IsValid():
        raise ValueError(f"Invalid sensors root path: {sensor_root}")

    sensor_groups = sorted(str(child.GetPath()) for child in sensors_root_prim.GetChildren())
    cameras = []
    sensors_by_type = {}
    ignored_container_types = {
        "Xform",
        "Scope",
        "Mesh",
        "GeomSubset",
        "Material",
        "Shader",
    }
    sensor_keywords = ("sensor", "lidar", "radar", "imu")

    for prim in Usd.PrimRange(sensors_root_prim):
        prim_path = str(prim.GetPath())
        prim_type = prim.GetTypeName() or ""
        prim_type_lower = prim_type.lower()

        if prim.IsA(UsdGeom.Camera):
            cameras.append(prim_path)
            continue

        is_sensor = any(keyword in prim_type_lower for keyword in sensor_keywords)
        if not is_sensor or prim_type in ignored_container_types:
            continue

        sensors_by_type.setdefault(prim_type, []).append(prim_path)

    cameras.sort()
    for sensor_paths in sensors_by_type.values():
        sensor_paths.sort()

    all_sensors = sorted(
        sensor_path
        for sensor_paths in sensors_by_type.values()
        for sensor_path in sensor_paths
    )

    return {
        "sensor_root": sensor_root,
        "sensor_groups": sensor_groups,
        "cameras": cameras,
        "sensors_by_type": dict(sorted(sensors_by_type.items())),
        "all_sensors": all_sensors,
    }


REQUESTED_CAMERA_SENSOR_REL_PATHS = (
    "chassis_link/sensors/front_owl/camera",
    "chassis_link/sensors/left_owl/camera",
    "chassis_link/sensors/right_owl/camera",
    "chassis_link/sensors/back_owl/camera",
    "chassis_link/sensors/back_owl/camera",  # duplicate kept intentionally; deduped below
)
REQUESTED_LIDAR_SENSOR_REL_PATH = "chassis_link/sensors/XT_32"
REQUESTED_IMU_SENSOR_REL_PATH = "chassis_link/sensors/chassis_imu/Imu_Sensor"
CAMERA_OUTPUT_NAME_BY_SENSOR = {
    "front_owl": "rgb_front",
    "left_owl": "rgb_left",
    "right_owl": "rgb_right",
    "back_owl": "rgb_back",
}


# def get_requested_sensor_paths(robot_prim_path):
#     """Build requested camera/lidar paths relative to the robot root path."""
#     unique_camera_rel_paths = list(dict.fromkeys(REQUESTED_CAMERA_SENSOR_REL_PATHS))
#     camera_paths = [f"{robot_prim_path}/{rel_path}" for rel_path in unique_camera_rel_paths]
#     lidar_root_path = f"{robot_prim_path}/{REQUESTED_LIDAR_SENSOR_REL_PATH}"
#     imu_path = f"{robot_prim_path}/{REQUESTED_IMU_SENSOR_REL_PATH}"
#     return camera_paths, lidar_root_path, imu_path


# def resolve_lidar_prim_path(stage, lidar_root_path):
#     """Resolve a lidar root path to the OmniLidar prim path required by LidarRtx."""
#     lidar_root_prim = stage.GetPrimAtPath(lidar_root_path)
#     if not lidar_root_prim.IsValid():
#         raise ValueError(f"Invalid requested lidar root path: {lidar_root_path}")

#     if lidar_root_prim.GetTypeName() == "OmniLidar":
#         return lidar_root_path

#     for prim in Usd.PrimRange(lidar_root_prim):
#         if prim.GetTypeName() == "OmniLidar":
#             return str(prim.GetPath())

#     raise RuntimeError(
#         f"Could not find an OmniLidar prim under lidar root: {lidar_root_path}"
#     )


def extract_rgb_from_rgba(rgba_frame, camera_obj):
    """Convert camera rgba output into an RGB array when possible."""
    if rgba_frame is None:
        return None

    rgba_arr = np.asarray(rgba_frame)

    # Most common case: H x W x 4
    if rgba_arr.ndim == 3 and rgba_arr.shape[-1] >= 3:
        return rgba_arr[:, :, :3]

    # Sometimes returns N x 4
    if rgba_arr.ndim == 2 and rgba_arr.shape[-1] >= 3:
        return rgba_arr[:, :3]

    # Flattened case: try to recover using configured resolution
    if rgba_arr.ndim == 1:
        width, height = camera_obj.get_resolution()
        expected = width * height * 4
        if rgba_arr.size == expected:
            try:
                return rgba_arr.reshape((height, width, 4))[:, :, :3]
            except ValueError:
                return None

    return None


def to_numpy_array(data):
    if isinstance(data, np.ndarray):
        return data
    if hasattr(data, "numpy"):
        try:
            return data.numpy()
        except Exception:
            pass
    if hasattr(data, "tolist"):
        return np.asarray(data.tolist())
    return np.asarray(data)


def ensure_vector_length(data, length, fill_value=0.0):
    """Return a float32 vector of fixed length from variable sensor payloads."""
    output = np.full((length,), fill_value, dtype=np.float32)
    arr = np.asarray(data, dtype=np.float32).reshape(-1)
    if arr.size > 0:
        output[: min(length, arr.size)] = arr[:length]
    return output


def parse_optional_bool(value):
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value in (0, 1):
            return bool(value)
        raise ValueError("Invalid SUCCESS integer. Use 0 or 1.")
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise ValueError(
        "Invalid SUCCESS value. Use one of: 1, 0, true, false, yes, no."
    )


def camera_output_folder_name(camera_path):
    sensor_subpath = camera_path.split("/sensors/")[-1]
    sensor_name = sensor_subpath.split("/")[0]
    default_name = sensor_name.replace("-", "_")
    return CAMERA_OUTPUT_NAME_BY_SENSOR.get(sensor_name, f"rgb_{default_name}")


def depth_output_folder_name(camera_path):
    sensor_subpath = camera_path.split("/sensors/")[-1]
    sensor_name = sensor_subpath.split("/")[0]
    default_name = sensor_name.replace("-", "_")
    return f"depth_{default_name}"


def ensure_rgb_image_uint8(rgb_frame, camera_obj):
    """Convert camera data into HxWx3 uint8, returning zeros if conversion fails."""
    width, height = camera_obj.get_resolution()
    fallback = np.zeros((height, width, 3), dtype=np.uint8)

    if rgb_frame is None:
        return fallback

    rgb_arr = np.asarray(rgb_frame)

    # Flattened pixel rows N x 3, reshape using camera resolution when possible.
    if rgb_arr.ndim == 2 and rgb_arr.shape[-1] == 3 and rgb_arr.shape[0] == width * height:
        rgb_arr = rgb_arr.reshape((height, width, 3))

    # Grayscale H x W -> H x W x 3
    if rgb_arr.ndim == 2 and rgb_arr.shape == (height, width):
        rgb_arr = np.repeat(rgb_arr[:, :, None], 3, axis=2)

    if rgb_arr.ndim != 3 or rgb_arr.shape[-1] < 3:
        return fallback

    rgb_arr = rgb_arr[:, :, :3]
    if np.issubdtype(rgb_arr.dtype, np.floating):
        finite = rgb_arr[np.isfinite(rgb_arr)]
        max_val = float(np.max(finite)) if finite.size > 0 else 0.0
        if max_val <= 1.0:
            rgb_arr = rgb_arr * 255.0

    rgb_arr = np.nan_to_num(rgb_arr, nan=0.0, posinf=255.0, neginf=0.0)
    return np.clip(rgb_arr, 0, 255).astype(np.uint8, copy=False)


def ensure_depth_image_float32(depth_frame, camera_obj):
    """Convert camera depth data into HxW float32 meters."""
    width, height = camera_obj.get_resolution()
    fallback = np.zeros((height, width), dtype=np.float32)

    if depth_frame is None:
        return fallback

    depth_arr = np.asarray(depth_frame)

    # Common depth shape: H x W x 1
    if depth_arr.ndim == 3 and depth_arr.shape[-1] >= 1:
        depth_arr = depth_arr[:, :, 0]

    # Flattened case: recover using configured resolution when possible.
    if depth_arr.ndim == 1 and depth_arr.size == width * height:
        depth_arr = depth_arr.reshape((height, width))

    if depth_arr.ndim != 2:
        return fallback

    if depth_arr.shape != (height, width):
        if depth_arr.size != width * height:
            return fallback
        depth_arr = depth_arr.reshape((height, width))

    depth_arr = np.asarray(depth_arr, dtype=np.float32)
    depth_arr = np.nan_to_num(depth_arr, nan=0.0, posinf=0.0, neginf=0.0)
    depth_arr[depth_arr < 0.0] = 0.0
    return depth_arr


def normalize_lidar_points(lidar_points):
    """Convert lidar packet payloads to Nx3 float32."""
    if lidar_points is None:
        return np.empty((0, 3), dtype=np.float32)

    arr = np.asarray(lidar_points, dtype=np.float32)
    if arr.size == 0:
        return np.empty((0, 3), dtype=np.float32)

    if arr.ndim == 1:
        if arr.size % 3 != 0:
            return np.empty((0, 3), dtype=np.float32)
        arr = arr.reshape(-1, 3)
    else:
        arr = arr.reshape(-1, arr.shape[-1])
        if arr.shape[-1] < 3:
            return np.empty((0, 3), dtype=np.float32)
        arr = arr[:, :3]

    arr = arr[np.isfinite(arr).all(axis=1)]
    return arr.astype(np.float32, copy=False)


def get_experiment_output_dir(script_path, exp_id_override=None):
    """Create MiniVLA/data/exp_<id> and return (id, path)."""
    exp_id = exp_id_override
    if not exp_id:
        exp_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    base_data_dir = script_path.resolve().parents[1] / "data"
    exp_dir = base_data_dir / f"exp_{exp_id}"
    if exp_dir.exists():
        raise FileExistsError(
            f"Experiment directory already exists: {exp_dir}. Set a new EXPERIMENT_ID."
        )
    exp_dir.mkdir(parents=True, exist_ok=False)
    return exp_id, exp_dir


def parse_camera_resolution_config(value):
    """Normalize CAMERA_RESOLUTION config to (width, height) or None."""
    if value is None:
        return None

    if isinstance(value, int):
        width = value
        height = value
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        width = int(value[0])
        height = int(value[1])
    else:
        raise ValueError(
            "CAMERA_RESOLUTION must be None, an int, or a 2-item tuple/list."
        )

    if width <= 0 or height <= 0:
        raise ValueError(
            f"Invalid CAMERA_RESOLUTION ({width}, {height}). Values must be > 0."
        )
    return (width, height)


assets_root_path = (
    get_assets_root_path()
)  # /home/ali/isaacsim_assets/Assets/Isaac/5.1

if not os.path.exists(assets_root_path):
    carb.log_error("Could not find Isaac Sim assets folder")
    simulation_app.close()
    sys.exit()

ENVIRONMENT_STAGE_PATH = str(
    Path(assets_root_path) / "Isaac/Environments/Office/office.usd"
)

if not os.path.exists(ENVIRONMENT_STAGE_PATH):
    raise FileNotFoundError(
        f"Could not find stage at {ENVIRONMENT_STAGE_PATH}"
    )

if not open_stage(ENVIRONMENT_STAGE_PATH):
    raise RuntimeError(f"Failed to open stage at {ENVIRONMENT_STAGE_PATH}")

my_world = World(stage_units_in_meters=1.0)

if ROBOT_ARTICULATION_NAME is None:
    ROBOT_ARTICULATION_NAME = Path(ROBOT_PRIM_PATH).name

NOVA_CARTER_PATH = (
    Path(assets_root_path) / "Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd"
)
add_reference_to_stage(
    usd_path=str(NOVA_CARTER_PATH), prim_path=ROBOT_PRIM_PATH
)
nova_1 = Articulation(prim_paths_expr=ROBOT_PRIM_PATH, name=ROBOT_ARTICULATION_NAME)

# set initial pose of the car so it doesn't collide with the environment before the simulation starts
initial_position = np.array([[0.0, 0.0, 0.0]]) / get_stage_units()
nova_1.set_world_poses(positions=initial_position)
while is_stage_loading():
    simulation_app.update()

sensor_inventory = get_robot_cameras_and_sensors(
    stage=get_current_stage(), robot_prim_path=ROBOT_PRIM_PATH
)
print("Nova Carter sensor root:", sensor_inventory["sensor_root"])
print("Nova Carter sensor groups:", sensor_inventory["sensor_groups"])
print("Nova Carter cameras:", sensor_inventory["cameras"])
print("Nova Carter sensors by type:", sensor_inventory["sensors_by_type"])

requested_camera_paths, requested_lidar_root_path, requested_imu_path = get_requested_sensor_paths(
    SENSORS_CONFIG, ROBOT_PRIM_PATH
)
requested_camera_resolution = parse_camera_resolution_config(CAMERA_RESOLUTION)
stage = get_current_stage()
for camera_path in requested_camera_paths:
    if not stage.GetPrimAtPath(camera_path).IsValid():
        raise ValueError(
            f"Requested camera path does not exist: {camera_path}\n"
            f"Available camera paths: {sensor_inventory['cameras']}"
        )
selected_lidar_path = resolve_lidar_prim_path(stage, requested_lidar_root_path)
if not stage.GetPrimAtPath(requested_imu_path).IsValid():
    raise ValueError(f"Requested IMU path does not exist: {requested_imu_path}")

print("Requested camera prims:")
for camera_path in requested_camera_paths:
    print(f"  - {camera_path}")
if requested_camera_resolution is not None:
    print("Requested camera resolution override:", requested_camera_resolution)
print("Requested lidar root prim:", requested_lidar_root_path)
print("Resolved lidar prim:", selected_lidar_path)
print("Requested IMU prim:", requested_imu_path)

rgb_cameras = {}
rtx_lidar = None
imu_sensor = None

try:
    for cam_idx, camera_path in enumerate(requested_camera_paths):
        camera_kwargs = {
            "prim_path": camera_path,
            "name": f"robot_rgb_camera_{cam_idx}",
        }
        if requested_camera_resolution is not None:
            camera_kwargs["resolution"] = requested_camera_resolution
        rgb_cameras[camera_path] = Camera(**camera_kwargs)
    rtx_lidar = LidarRtx(prim_path=selected_lidar_path, name="robot_rtx_lidar")
    imu_sensor = IMUSensor(prim_path=requested_imu_path, name="robot_imu_sensor")

    # joint_names = nova_1.get_joint_names()
    # print("joint names: ", joint_names)

    NOVA_WHEEL_DOF_NAMES = ["joint_wheel_left", "joint_wheel_right"]
    my_world.reset()

    # get articulation DOF names using the utility function
    dof_names = get_articulation_dof_names(nova_1, robot_prim_path=ROBOT_PRIM_PATH)
    print("articulation DOF names: ", dof_names)

    for camera_obj in rgb_cameras.values():
        camera_obj.initialize()
        camera_obj.add_distance_to_image_plane_to_frame()
    for camera_path, camera_obj in rgb_cameras.items():
        print(f"{camera_path} effective resolution: {camera_obj.get_resolution()}")
    rtx_lidar.initialize()
    imu_sensor.initialize()
    rtx_lidar.attach_annotator("IsaacExtractRTXSensorPointCloudNoAccumulator")
    my_world.play()

    # Warmup render frames to let sensor annotators start producing stable buffers.
    for _ in range(3):
        my_world.step(render=True)

    # Resolve wheel indices after reset/initialization.
    NOVA_WHEEL_DOF_INDICES = [
        nova_1.get_dof_index(dof_name) for dof_name in NOVA_WHEEL_DOF_NAMES
    ]
    missing_wheel_dofs = [
        dof_name
        for dof_name, dof_index in zip(
            NOVA_WHEEL_DOF_NAMES, NOVA_WHEEL_DOF_INDICES
        )
        if dof_index is None
    ]
    if missing_wheel_dofs:
        raise RuntimeError(
            "Could not resolve wheel DOF indices for "
            f"{missing_wheel_dofs}. Available joint names: {nova_1.get_joint_names()}"
        )
    print(
        f"Nova Carter wheel DOF indices: {dict(zip(NOVA_WHEEL_DOF_NAMES, NOVA_WHEEL_DOF_INDICES))}"
    )
    print(
        f"Starting capture loop for {NUM_FRAMES} frames.",
        flush=True,
    )

    exp_id, exp_dir = get_experiment_output_dir(
        Path(__file__), exp_id_override=EXPERIMENT_ID
    )
    lidar_output_dir = exp_dir / "lidar"
    lidar_output_dir.mkdir(parents=True, exist_ok=True)
    camera_output_dirs = {}
    depth_output_dirs = {}
    for camera_path in requested_camera_paths:
        camera_dir = exp_dir / camera_output_folder_name(camera_path)
        camera_dir.mkdir(parents=True, exist_ok=True)
        camera_output_dirs[camera_path] = camera_dir
        depth_dir = exp_dir / depth_output_folder_name(camera_path)
        depth_dir.mkdir(parents=True, exist_ok=True)
        depth_output_dirs[camera_path] = depth_dir
    print(f"Saving dataset to: {exp_dir}", flush=True)

    success_flag = parse_optional_bool(SUCCESS)
    instruction_text = INSTRUCTION_TEXT
    target_id = TARGET_ID
    seed = SEED

    actions_log = []
    poses_log = []
    imu_log = []

    wheel_command = np.array(
        [[WHEEL_ANGULAR_VELOCITY, WHEEL_ANGULAR_VELOCITY]], dtype=np.float32,
    )
    wheel_indices = NOVA_WHEEL_DOF_INDICES

    for frame_idx in range(NUM_FRAMES):
        loop_start_t = time.perf_counter()
        nova_1.set_joint_velocities(
            wheel_command, joint_indices=wheel_indices
        )
        my_world.step(render=True)

        rgb_frames_by_camera = {}
        camera_shape_summary = []
        for camera_path, camera_obj in rgb_cameras.items():
            rgba_frame = camera_obj.get_rgba()
            rgb_frame = extract_rgb_from_rgba(rgba_frame, camera_obj)
            rgb_frames_by_camera[camera_path] = rgb_frame
            rgb_image = ensure_rgb_image_uint8(rgb_frame, camera_obj)
            rgb_output_path = camera_output_dirs[camera_path] / f"{frame_idx:06d}.png"
            Image.fromarray(rgb_image, mode="RGB").save(rgb_output_path)
            depth_frame = camera_obj.get_depth()
            depth_image = ensure_depth_image_float32(depth_frame, camera_obj)
            depth_output_path = depth_output_dirs[camera_path] / f"{frame_idx:06d}.npy"
            np.save(depth_output_path, depth_image)
            raw_rgba_shape = None if rgba_frame is None else np.asarray(rgba_frame).shape
            raw_depth_shape = None if depth_frame is None else np.asarray(depth_frame).shape
            camera_label = camera_path.split("/sensors/")[-1]
            camera_shape_summary.append(
                f"{camera_label}: raw={raw_rgba_shape}, rgb={None if rgb_frame is None else rgb_frame.shape}, "
                f"depth_raw={raw_depth_shape}, depth={depth_image.shape}"
            )

        lidar_frame = rtx_lidar.get_current_frame()
        lidar_packet = lidar_frame.get(
            "IsaacExtractRTXSensorPointCloudNoAccumulator", None
        )
        if lidar_packet is None:
            lidar_points = np.empty((0, 3), dtype=np.float32)
        elif isinstance(lidar_packet, dict):
            lidar_points = lidar_packet.get("data", np.empty((0, 3), dtype=np.float32))
        else:
            lidar_points = np.asarray(lidar_packet)
        lidar_points = normalize_lidar_points(lidar_points)
        lidar_output_path = lidar_output_dir / f"{frame_idx:06d}.npy"
        np.save(lidar_output_path, lidar_points.astype(np.float32, copy=False))

        world_positions, world_orientations = nova_1.get_world_poses()
        x, y, z = world_positions[0]
        qw, qx, qy, qz = ensure_vector_length(world_orientations[0], 4, fill_value=0.0)
        frame_step_ms = (time.perf_counter() - loop_start_t) * 1000.0
        imu_frame = imu_sensor.get_current_frame()
        imu_lin_acc = ensure_vector_length(
            to_numpy_array(imu_frame.get("lin_acc", np.zeros(3, dtype=np.float32))), 3
        )
        imu_ang_vel = ensure_vector_length(
            to_numpy_array(imu_frame.get("ang_vel", np.zeros(3, dtype=np.float32))), 3
        )
        imu_orientation = ensure_vector_length(
            to_numpy_array(
                imu_frame.get("orientation", np.array([1, 0, 0, 0], dtype=np.float32))
            ),
            4,
        )
        imu_time = imu_frame.get("time", None)
        imu_step = imu_frame.get("physics_step", None)
        imu_time_value = np.nan if imu_time is None else float(imu_time)

        actions_log.append(wheel_command[0].astype(np.float32, copy=True))
        poses_log.append(
            np.array([x, y, z, qw, qx, qy, qz], dtype=np.float32)
        )
        imu_log.append(
            np.array(
                [
                    imu_lin_acc[0],
                    imu_lin_acc[1],
                    imu_lin_acc[2],
                    imu_ang_vel[0],
                    imu_ang_vel[1],
                    imu_ang_vel[2],
                    imu_orientation[0],
                    imu_orientation[1],
                    imu_orientation[2],
                    imu_orientation[3],
                    imu_time_value,
                ],
                dtype=np.float32,
            )
        )

        frame_sensor_data = {
            "rgb_by_camera": rgb_frames_by_camera,
            "depth_by_camera": {
                camera_path: depth_output_dirs[camera_path] / f"{frame_idx:06d}.npy"
                for camera_path in requested_camera_paths
            },
            "lidar_points": lidar_points,
            "imu": {
                "time": imu_time,
                "physics_step": imu_step,
                "lin_acc": imu_lin_acc,
                "ang_vel": imu_ang_vel,
                "orientation": imu_orientation,
            },
        }

        print(
            f"frame {frame_idx + 1:03d}: "
            f"x={x:.4f}, y={y:.4f}, z={z:.4f}, "
            f"camera_data=[{' | '.join(camera_shape_summary)}], "
            f"lidar_points={lidar_points.shape[0]}, "
            f"imu_time={imu_time}, imu_step={imu_step}, "
            f"imu_lin_acc=({imu_lin_acc[0]:.4f},{imu_lin_acc[1]:.4f},{imu_lin_acc[2]:.4f}), "
            f"imu_ang_vel=({imu_ang_vel[0]:.4f},{imu_ang_vel[1]:.4f},{imu_ang_vel[2]:.4f}), "
            f"imu_orientation=({imu_orientation[0]:.4f},{imu_orientation[1]:.4f},{imu_orientation[2]:.4f},{imu_orientation[3]:.4f}), "
            f"step_ms={frame_step_ms:.1f}",
            flush=True,
        )

    actions_array = np.asarray(actions_log, dtype=np.float32).reshape(-1, 2)
    poses_array = np.asarray(poses_log, dtype=np.float32).reshape(-1, 7)
    imu_array = np.asarray(imu_log, dtype=np.float32).reshape(-1, 11)

    np.save(exp_dir / "actions.npy", actions_array)
    np.save(exp_dir / "poses.npy", poses_array)
    np.save(exp_dir / "imu.npy", imu_array)

    meta = {
        "instruction": instruction_text,
        "target_id": target_id,
        "seed": seed,
        "success": success_flag,
        "exp_id": exp_id,
        "num_frames_requested": NUM_FRAMES,
        "num_frames_captured": int(actions_array.shape[0]),
        "robot_prim_path": ROBOT_PRIM_PATH,
        "camera_paths": requested_camera_paths,
        "depth_camera_paths": requested_camera_paths,
        "depth_annotator": "distance_to_image_plane",
        "lidar_path": selected_lidar_path,
        "imu_path": requested_imu_path,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    with (exp_dir / "meta.json").open("w", encoding="utf-8") as meta_file:
        json.dump(meta, meta_file, indent=2)
    print(
        "Saved dataset files: actions.npy, poses.npy, imu.npy, lidar/*.npy, rgb_*/.png, depth_*/.npy, meta.json",
        flush=True,
    )
    print("Capture loop completed.", flush=True)

    zero_wheel_command = np.zeros_like(wheel_command)
    nova_1.set_joint_velocities(
        zero_wheel_command, joint_indices=wheel_indices
    )
    my_world.step(render=True)
    my_world.stop()
finally:
    # Cleanup without swallowing exceptions from the main capture path.
    for camera_obj in rgb_cameras.values():
        camera_obj.pause()
        camera_obj.destroy()
    if imu_sensor is not None:
        imu_sensor.pause()
    if rtx_lidar is not None:
        rtx_lidar.pause()
        rtx_lidar.detach_all_writers()
        rtx_lidar.detach_all_annotators()

    rgb_cameras = {}
    imu_sensor = None
    rtx_lidar = None
    gc.collect()
    simulation_app.close(wait_for_replicator=False)
