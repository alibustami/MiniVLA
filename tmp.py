import os
import sys
from pathlib import Path
import numpy as np

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import carb
server_check = carb.settings.get_settings().get_as_string("/persistent/isaac/asset_root/default")
print(server_check)

from pxr import UsdPhysics
from isaacsim.core.api import World
from isaacsim.storage.native import get_assets_root_path 
from isaacsim.core.utils.stage import (
    add_reference_to_stage,
    get_current_stage,
    get_stage_units,
    is_stage_loading,
    open_stage,
)
from isaacsim.core.prims import Articulation


def get_articulation_dof_names(articulation: Articulation, robot_prim_path: str) -> list[str]:
    # First try direct API support when available.
    names = list(getattr(articulation, "dof_names", []) or [])
    if names:
        return names

    # Fallback: infer controllable joint names from USD joints under the robot path.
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

assets_root_path = get_assets_root_path() # /home/ali/isaacsim_assets/Assets/Isaac/5.1

if assets_root_path is None or not os.path.exists(assets_root_path):
    carb.log_error("Could not find Isaac Sim assets folder")
    simulation_app.close()
    sys.exit()

ENVIRONMENT_STAGE_PATH = str(Path(assets_root_path) / "Isaac/Environments/Office/office.usd")

if not os.path.exists(ENVIRONMENT_STAGE_PATH):
    raise FileNotFoundError(f"Could not find stage at {ENVIRONMENT_STAGE_PATH}")

if not open_stage(ENVIRONMENT_STAGE_PATH):
    raise RuntimeError(f"Failed to open stage at {ENVIRONMENT_STAGE_PATH}")

while is_stage_loading():
    simulation_app.update()

my_world = World(stage_units_in_meters=1.0)

NOVA_CARTER_PATH = Path(assets_root_path) / "Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd"
ROBOT_PRIM_PATH = "/World/Robot"
add_reference_to_stage(usd_path=str(NOVA_CARTER_PATH), prim_path=ROBOT_PRIM_PATH)
nova_1 = my_world.scene.add(Articulation(prim_paths_expr=ROBOT_PRIM_PATH, name="nova_1"))

# set initial pose of the car so it doesn't collide with the environment before the simulation starts
initial_position = np.array([[0.0, 0.0, 0.0]]) / get_stage_units()
nova_1.set_world_poses(positions=initial_position)

while is_stage_loading():
    simulation_app.update()

my_world.reset()

# Print all controllable DOFs so you can target them by name.
dof_names = get_articulation_dof_names(nova_1, ROBOT_PRIM_PATH)
print(f"Nova Carter controllable DOFs ({len(dof_names)} total):")
for name in dof_names:
    print(f"  {nova_1.get_dof_index(name)}: {name}")

# Drive forward using wheel joints found across this repo.
wheel_dof_names = ["joint_wheel_left", "joint_wheel_right"]
wheel_dof_indices = [nova_1.get_dof_index(name) for name in wheel_dof_names]
print(f"Wheel DOF indices: {dict(zip(wheel_dof_names, wheel_dof_indices))}")

joint_velocities = np.zeros((1, nova_1.num_dof), dtype=np.float32)
joint_velocities[0, wheel_dof_indices] = [2.0, 2.0]
nova_1.set_joint_velocities(joint_velocities)

for _ in range(240):
    my_world.step(render=False)

nova_1.set_joint_velocities(np.zeros((1, nova_1.num_dof), dtype=np.float32))
for _ in range(30):
    my_world.step(render=False)

simulation_app.close()
