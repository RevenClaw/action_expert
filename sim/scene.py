"""Our cube, bin and tabletop problem, registered with LIBERO without editing LIBERO itself."""
import pathlib

import numpy as np
import robosuite.utils.transform_utils as T

import sim  # noqa: F401  (sets LIBERO paths before the imports below)
from libero.libero.envs.base_object import register_object
import libero.libero.envs.problems  # noqa: F401  (fills TASK_MAPPING)
from libero.libero.envs.bddl_base_domain import TASK_MAPPING, register_problem
from libero.libero.envs.regions import REGION_SAMPLERS, Libero100TableRegionSampler
from robosuite.models.objects import MujocoXMLObject

ASSETS = pathlib.Path(__file__).resolve().parent / "assets"

BIN_INNER_HALF = 0.08  # m, half the inside width of the bin
BIN_HALF_HEIGHT = 0.025
CUBE_HALF = 0.02
YAW_RANGE = (-0.25, 0.25)  # rad, random turn of the cube at reset


class _LocalObject(MujocoXMLObject):
    category_name = ""

    def __init__(self, name, rotation):
        super().__init__(
            str(ASSETS / f"{self.category_name}.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=False,
        )
        self.rotation = rotation
        self.rotation_axis = "z"
        self.object_properties = {"vis_site_names": {}}


@register_object
class RedCube(_LocalObject):
    category_name = "red_cube"

    def __init__(self, name="red_cube"):
        super().__init__(name, YAW_RANGE)


@register_object
class OpenBin(_LocalObject):
    category_name = "open_bin"

    def __init__(self, name="open_bin"):
        super().__init__(name, (0.0, 0.0))


# Region sizes in the task file are exact ranges for the object's centre.
REGION_SAMPLERS["cube_bin_tabletop"] = {"table": Libero100TableRegionSampler}

# LIBERO's register_problem returns None, so its classes can only be reached through the registry.
LiberoTabletop = TASK_MAPPING["libero_tabletop_manipulation"]


class Cube_Bin_Tabletop(LiberoTabletop):
    """LIBERO's tabletop (same robot, table, front and wrist cameras) with our objects and success rule."""

    def _setup_camera(self, mujoco_arena):
        super()._setup_camera(mujoco_arena)  # keeps LIBERO's agentview pose
        # Side view for our own videos; never sent to the model.
        eye, target = np.array([0.55, -1.05, 1.55]), np.array([-0.15, 0.05, 0.98])
        back = (eye - target) / np.linalg.norm(eye - target)
        right = np.cross([0, 0, 1.0], back)
        right /= np.linalg.norm(right)
        quat = T.convert_quat(T.mat2quat(np.stack([right, np.cross(back, right), back], axis=1)), to="wxyz")
        mujoco_arena.set_camera(camera_name="viewer", pos=eye, quat=quat, camera_attribs={"fovy": "45"})

    def success_parts(self):
        """The separate conditions behind success, so a failure can be explained."""
        cube, bin_ = self.objects_dict["red_cube_1"], self.objects_dict["open_bin_1"]
        cube_id, bin_id = self.obj_body_id[cube.name], self.obj_body_id[bin_.name]
        d = self.sim.data
        rel = d.body_xmat[bin_id].reshape(3, 3).T @ (d.body_xpos[cube_id] - d.body_xpos[bin_id])
        speed = np.linalg.norm(d.get_joint_qvel(cube.joints[0])[:3])
        return {
            "inside": bool(np.all(np.abs(rel[:2]) < BIN_INNER_HALF) and abs(rel[2]) < BIN_HALF_HEIGHT),
            "touching_bin": bool(self.check_contact(cube, bin_)),
            "released": not self.check_contact(self.robots[0].gripper, cube),
            "at_rest": bool(speed < 0.02),
        }

    def _check_success(self):
        return all(self.success_parts().values())


register_problem(Cube_Bin_Tabletop)
