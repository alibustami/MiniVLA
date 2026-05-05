from typing import TYPE_CHECKING, List

from pxr import UsdPhysics

from mini_vla.config import load_config
import numpy as np
if TYPE_CHECKING:
    from isaacsim.core.prims import Articulation


def get_articulation_dof_names(
    articulation: "Articulation", robot_prim_path: str
) -> List[str]:
    # Import lazily so this module can be imported before SimulationApp is initialized.
    from isaacsim.core.utils.stage import get_current_stage

    # check if api support is available
    names = list(getattr(articulation, "dof_names", []) or [])
    if names:
        return names

    # fallback: infer controllable joint names from USD joints
    stage = get_current_stage()
    names = []
    for prim in stage.Traverse():
        if not str(prim.GetPath()).startswith(robot_prim_path):
            continue
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint_name = prim.GetName()
        try:
            articulation.get_dof_index(joint_name)
            names.append(joint_name)
        except Exception:
            continue
    return names



def get_requested_sensor_paths(sensors_config, robot_prim_path):
    sensors_relative_path = sensors_config["nova_carter"]["sensors_relative_path"]
    requested_lidar = sensors_config["nova_carter"]["requested_lidar"]
    requested_imu = sensors_config["nova_carter"]["requested_imu"]
    
    requested_camera_mode = sensors_config["nova_carter"]["requested_camera"]
    cameras = ["front", "left", "back", "right"]
    # /World/nova_carter/chassis_link/sensors/front_hawk/right/camera_right
    if "owl" == requested_camera_mode:
        requested_camera = [f"{cam}_owl" for cam in cameras]
        unique_camera_relative_paths = [f"{sensors_relative_path}/{req_cam}/camera" for req_cam in requested_camera]
        camera_paths = [f"{robot_prim_path}/{rel_path}" for rel_path in unique_camera_relative_paths]
    elif "hawk" == requested_camera_mode:
        requested_camera = [f"{cam}_hawk" for cam in cameras]
        # /World/nova_carter/chassis_link/sensors/front_hawk/right/camera_right -> 
        # we will be taking the "right" camera for now since it has the best view of the front of the robot
        # but we can easily switch to left or front if needed
        unique_camera_relative_paths = [f"{sensors_relative_path}/{req_cam}/right/camera_right" for req_cam in requested_camera]
        camera_paths = [f"{robot_prim_path}/{rel_path}" for rel_path in unique_camera_relative_paths]
    else:
        raise ValueError(f"Unsupported requested_camera_mode: {requested_camera_mode}")
        

    # unique_lidar_relative_paths = f"{sensors_relative_path}/{requested_lidar}" # for req_lidar in requested_lidar
    lidar_paths = f"{robot_prim_path}/{sensors_relative_path}/{requested_lidar}" #for rel_path in unique_lidar_relative_paths

    # unique_imu_relative_paths = f"{sensors_relative_path}/{requested_imu}" #for req_imu in requested_imu]
    imu_paths = f"{robot_prim_path}/{sensors_relative_path}/{requested_imu}" #for rel_path in unique_imu_relative_paths

    return camera_paths, lidar_paths, imu_paths


# def resolve_lidar_prim_path(stage, lidar_path_path):
#     lidar_root_prim = stage.GetPrimAtPath(lidar_path_path)
#     if not lidar_root_prim.IsValid():
#         raise ValueError(f"Lidar root prim not found at path: {lidar_path_path}")
    
#     if lidar_root_prim.GetTypeName() == "OmniLidar":
#         return lidar_root_prim
    
#     for prim in Usd.PrimRange(lidar_root_prim):
#         if prim.GetTypeName() == "OmniLidar":
#             return str(prim.GetPath())
        
#     raise ValueError(f"OmniLidar prim not found under lidar root path: {lidar_path_path}")

def resolve_lidar_prim_path(stage, lidar_root_path):
    """Resolve a lidar root path to the OmniLidar prim path required by LidarRtx."""
    lidar_root_prim = stage.GetPrimAtPath(lidar_root_path)
    if not lidar_root_prim.IsValid():
        raise ValueError(f"Invalid requested lidar root path: {lidar_root_path}")

    if lidar_root_prim.GetTypeName() == "OmniLidar":
        return lidar_root_path

    for prim in Usd.PrimRange(lidar_root_prim):
        if prim.GetTypeName() == "OmniLidar":
            return str(prim.GetPath())

    raise RuntimeError(
        f"Could not find an OmniLidar prim under lidar root: {lidar_root_path}"
    )

def extract_rgb_from_rgba(rgba_frame, camera_obj):
    if rgba_frame is None:
        return None
    
    rgba_arr = np.asarray(rgba_frame)

    # most common case: H x W x 4
    if rgba_arr.ndim == 3 and rgba_arr.shape[2] == 4:
        return rgba_arr[:, :, :3]
    
    # sometimes return N x 4
    if rgba_arr.ndim == 2 and rgba_arr.shape[-1] >= 3:
        return rgba_arr[:, :3]
    
    # flattened case: try to recover using configured resolution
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

# def get_robot_sensors_and_cameras(stage, robot_prim_path):
#     sensor_root = f"{robot_prim_path}/chassis_link/sensors"
#     sensors_root_prim = stage.GetPrimAtPath(sensor_root)
#     if not sensors_root_prim.IsValid():
#         raise ValueError(f"Sensor root prim not found at path: {sensor_root}")
    
#     sensor_groups = sorted(str(child.GetPath()) for child in sensors_root_prim.getChildren())
#     cameras = []
#     sensors_by_type = {}
#     ignored_container_types = {
#         "Xform",
#         "Scope",
#         "Mesh",
#         "GeomSubset",
#         "Material",
#         "Shader",
#     }
#     sensor_keywords = ("sensor", "camera", "lidar", "imu", "radar")

if __name__ == "__main__":
    config = load_config("config.yaml")
    
    print(get_request_sensor_paths(config, "/World/nova_carter"))