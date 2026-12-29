"""Step 4 check: run the scripted pick-and-place several times and save a video of the first trials.

    python scripts/run_scripted.py --trials 20 --videos 2
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import imageio

import sim
from sim.env import CONTROL_HZ, CubeBinEnv
from sim.rollout import video_frame
from sim.scripted import ScriptedPickPlace

p = argparse.ArgumentParser()
p.add_argument("--trials", type=int, default=20)
p.add_argument("--videos", type=int, default=1)
p.add_argument("--seed", type=int, default=0, help="trial i uses seed + i")
p.add_argument("--max-steps", type=int, default=300)
a = p.parse_args()

env, wins = CubeBinEnv(), 0
for i in range(a.trials):
    env.seed(a.seed + i)
    obs, policy, success = env.reset(), ScriptedPickPlace(), False
    out = sim.ROOT / "outputs" / f"scripted_{i}.mp4"
    video = imageio.get_writer(out, fps=CONTROL_HZ, macro_block_size=16) if i < a.videos else None
    start = obs["cube_pos"][:2]
    for t in range(a.max_steps):
        obs, success = env.step(policy.act(obs))
        if video:
            video.append_data(video_frame(env, obs))
        if success and policy.phase == 7:
            break
    wins += success
    print(f"trial {i:2d} cube start {start.round(3)} {'success' if success else 'FAIL at ' + policy.name + ' ' + str(env.success_parts())} after {t + 1} steps", flush=True)
    if video:
        video.close()
        print("  saved", out)
print(f"success: {wins}/{a.trials}")
env.close()
sys.exit(wins != a.trials)
