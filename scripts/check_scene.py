"""Step 1-2 check: load the scene and save every camera view with the hand high and close to the cube.

    python scripts/check_scene.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import imageio
import numpy as np

import sim
from sim.env import CubeBinEnv
from sim.scripted import ScriptedPickPlace

env = CubeBinEnv(seed=0)
obs = env.reset()


def row(o):
    return np.hstack([o["front_image"], o["wrist_image"], env.render_viewer(256, 342)])


rows = [row(obs)]
policy = ScriptedPickPlace()
while policy.phase < 2:
    obs, _ = env.step(policy.act(obs))
rows.append(row(obs))
out = sim.ROOT / "outputs" / "cameras.png"
imageio.imwrite(out, np.vstack(rows))
print("cube", obs["cube_pos"].round(3), "bin", obs["bin_pos"].round(3), "hand", obs["state"][:3].round(3))
print("saved", out, "(columns: front, wrist, viewer; rows: hand high, hand at cube)")
env.close()
