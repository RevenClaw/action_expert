"""CubeBinEnv: small interface over the LIBERO environment.

Action (7 values in [-1, 1], the LIBERO / pi05_libero format), at 20 Hz:
  0-2 hand position change (1.0 = 5 cm target offset), 3-5 hand rotation change (1.0 = 0.5 rad), 6 gripper (-1 open, +1 close)
"""
import math

import numpy as np

from sim import scene  # noqa: F401  (registers the objects and problem)
from libero.libero.envs.env_wrapper import ControlEnv

TASK = scene.ASSETS.parent / "tasks" / "red_cube_in_bin.bddl"
CONTROL_HZ = 20
IMAGE_SIZE = 256  # LIBERO's training render size
FRONT, WRIST = "agentview", "robot0_eye_in_hand"
IDLE = np.array([0, 0, 0, 0, 0, 0, -1.0])


def quat_to_axis_angle(q):
    """Quaternion (x, y, z, w) to axis-angle, with the same convention as openpi's LIBERO client."""
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(1.0 - w * w)
    return np.zeros(3) if math.isclose(den, 0.0) else np.asarray(q[:3]) * 2.0 * math.acos(w) / den


class CubeBinEnv:
    def __init__(self, seed=0, horizon=1000):
        self._env = ControlEnv(
            str(TASK), camera_names=[FRONT, WRIST], camera_heights=IMAGE_SIZE, camera_widths=IMAGE_SIZE,
            control_freq=CONTROL_HZ, horizon=horizon, ignore_done=True,
            hard_reset=False,  # keep the loaded scene between resets; rebuilding it each time grows memory by ~35 MB per reset
        )
        self.prompt = "pick up the red cube and place it in the bin"
        self.seed(seed)

    def seed(self, seed):
        self._env.seed(seed)

    def reset(self, settle_steps=10):
        self._env.reset()
        for _ in range(settle_steps):  # let the objects drop onto the table
            raw = self._env.step(IDLE)[0]
        return self._observe(raw)

    def step(self, action):
        raw, _, success, _ = self._env.step(np.clip(np.asarray(action, dtype=float), -1, 1))
        return self._observe(raw), bool(success)

    def _observe(self, raw):
        # The renderer's images are turned 180 degrees to match the model's training images.
        return {
            "front_image": np.ascontiguousarray(raw[f"{FRONT}_image"][::-1, ::-1]),
            "wrist_image": np.ascontiguousarray(raw[f"{WRIST}_image"][::-1, ::-1]),
            "state": np.concatenate([raw["robot0_eef_pos"], quat_to_axis_angle(raw["robot0_eef_quat"]), raw["robot0_gripper_qpos"]]),
            "joint_pos": np.array(raw["robot0_joint_pos"]),
            "cube_pos": np.array(raw["red_cube_1_pos"]),
            "bin_pos": np.array(raw["open_bin_1_pos"]),
        }

    def render_viewer(self, height=480, width=640):
        return self.sim.render(camera_name="viewer", height=height, width=width)[::-1]

    @property
    def sim(self):
        return self._env.sim

    @property
    def joint_limits(self):
        m = self.sim.model
        return np.array([m.jnt_range[m.joint_name2id(f"robot0_joint{i}")] for i in range(1, 8)])

    def success_parts(self):
        return self._env.env.success_parts()

    def close(self):
        self._env.close()
