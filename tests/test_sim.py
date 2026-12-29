import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import sim
from sim.env import FRONT, IDLE, WRIST, CubeBinEnv
from sim.scripted import ScriptedPickPlace


@pytest.fixture(scope="module")
def env():
    e = CubeBinEnv(seed=0)
    yield e
    e.close()


def run(env, action, n):
    for _ in range(n):
        obs, _ = env.step(action)
    return obs


def test_observation_format(env):
    obs = env.reset()
    for key in ("front_image", "wrist_image"):
        assert obs[key].shape == (256, 256, 3) and obs[key].dtype == np.uint8 and obs[key].std() > 5
    assert obs["state"].shape == (8,) and obs["joint_pos"].shape == (7,)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("sign", [1, -1])
def test_hand_moves_along_commanded_axis(env, axis, sign):
    before = env.reset()["state"][:3]
    action = IDLE.copy()
    action[axis] = 0.3 * sign
    run(env, action, 10)
    obs = run(env, IDLE, 5)
    moved = obs["state"][:3] - before
    assert moved[axis] * sign > 0.03
    assert np.all(np.abs(np.delete(moved, axis)) < 0.01)
    limits = env.joint_limits
    assert np.all(obs["joint_pos"] > limits[:, 0]) and np.all(obs["joint_pos"] < limits[:, 1])


def test_hand_rotates_about_vertical(env):
    before = env.reset()["joint_pos"]
    action = IDLE.copy()
    action[5] = 0.2
    after = run(env, action, 10)["joint_pos"]
    assert abs(after[6] - before[6]) > 0.1


def test_gripper_opens_and_closes(env):
    env.reset()
    close = IDLE.copy()
    close[6] = 1
    width = lambda o: o["state"][6] - o["state"][7]
    assert width(run(env, close, 15)) < 0.01
    assert width(run(env, IDLE, 15)) > 0.07


def test_same_seed_same_scene_and_positions_stay_in_range(env):
    starts = []
    for seed in (3, 3, 4):
        env.seed(seed)
        obs = env.reset()
        starts.append(np.concatenate([obs["cube_pos"], obs["bin_pos"]]))
        assert -0.105 < obs["cube_pos"][0] < -0.015 and -0.165 < obs["cube_pos"][1] < -0.075
        assert not all(env.success_parts().values())
    assert np.allclose(starts[0], starts[1]) and not np.allclose(starts[0], starts[2])


def test_success_only_after_release(env):
    """The cube held inside the bin must not count; letting go must."""
    env.seed(0)
    obs, policy, held_inside = env.reset(), ScriptedPickPlace(release_height=0.004), False  # lowers the cube to the bin floor
    for _ in range(300):
        action = policy.act(obs)
        obs, success = env.step(action)
        if policy.phase < 6:
            assert not success
            held_inside |= env.success_parts()["inside"]
        if success:
            break
    assert success and policy.phase >= 6
    assert held_inside


def test_stock_libero_scene_loads_and_cameras_match(env):
    from libero.libero.envs.env_wrapper import ControlEnv

    task = next((sim.LIBERO_ROOT / "libero/libero/bddl_files/libero_spatial").glob("*between_the_plate*"))
    stock = ControlEnv(str(task), camera_names=[FRONT, WRIST], camera_heights=256, camera_widths=256)
    try:
        assert stock.reset()[f"{FRONT}_image"].std() > 5
        env.reset()
        for cam in (FRONT, WRIST):
            a, b = stock.sim.model, env.sim.model
            i, j = a.camera_name2id(cam), b.camera_name2id(cam)
            assert np.allclose(a.cam_pos[i], b.cam_pos[j]) and np.allclose(a.cam_quat[i], b.cam_quat[j])
            assert a.cam_fovy[i] == b.cam_fovy[j]
    finally:
        stock.close()
