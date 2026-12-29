"""Let a policy server control the simulated Panda, save videos and log the results.

    python scripts/run_policy.py --port 4199 --trials 3    # fake server
    python scripts/run_policy.py --trials 3                # real model, through the tunnel on port 4100
"""
import argparse
import datetime
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import imageio
import numpy as np

import sim
from sim.client import DEFAULT_PORT, PolicyClient, PolicyError
from sim.env import CONTROL_HZ, CubeBinEnv
from sim.rollout import run_episode

p = argparse.ArgumentParser()
p.add_argument("--host", default="localhost")
p.add_argument("--port", type=int, default=DEFAULT_PORT)
p.add_argument("--prompt", help="default: the task's own prompt")
p.add_argument("--trials", type=int, default=1)
p.add_argument("--videos", type=int, default=1, help="record the first N trials")
p.add_argument("--seed", type=int, default=0, help="trial i uses seed + i")
p.add_argument("--replan-steps", type=int, default=5)
p.add_argument("--max-steps", type=int, default=300)
p.add_argument("--live", action="store_true", help="watch in a window at real speed, with the real waits for the model")
a = p.parse_args()

try:
    client = PolicyClient(a.host, a.port)
except PolicyError as e:
    sys.exit(str(e))
kind = "fake" if client.metadata.get("fake") else client.metadata.get("model", "model")
print(f"connected to {a.host}:{a.port}: {'FAKE server, not the model' if kind == 'fake' else client.metadata}", flush=True)

env = CubeBinEnv()
prompt = a.prompt or env.prompt
live = None
if a.live:
    from sim.live import LiveView

    live = LiveView()
run_dir = sim.ROOT / "outputs" / f"{kind}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
run_dir.mkdir(parents=True)
latency, outcomes = [], []
for i in range(a.trials):
    env.seed(a.seed + i)
    video, tmp = None, run_dir / f"trial_{i}.mp4"
    if i < a.videos:
        video = imageio.get_writer(tmp, fps=CONTROL_HZ, macro_block_size=16)
    if live:
        live.new_trial(f"{'FAKE server' if kind == 'fake' else kind}   trial {i + 1}/{a.trials}")
    r = run_episode(env, client, prompt, a.replan_steps, a.max_steps, on_frame=video.append_data if video else None, live=live)
    if video:
        video.close()
        if tmp.exists():  # no file if the episode was aborted before its first step
            tmp.rename(run_dir / f"trial_{i}_{r['outcome']}.mp4")
    with open(run_dir / "results.jsonl", "a") as f:
        f.write(json.dumps({"trial": i, "seed": a.seed + i, "prompt": prompt, "server": client.metadata, **r}) + "\n")
    latency += r["latency_ms"]
    outcomes.append(r["outcome"])
    print(f"trial {i}: {r['outcome']} after {r['steps']} steps, closest hand-to-cube {r['min_hand_cube_m'] * 100:.1f} cm", flush=True)
    if r["outcome"] == "aborted":
        print(r["error"])
    if live:
        live.hold(f"{r['outcome'].upper()} after {r['steps']} steps")
    if r["outcome"] in ("aborted", "stopped") or (live and live.stopped):
        break
if latency:
    print(f"round trip: median {np.median(latency):.0f} ms, p95 {np.percentile(latency, 95):.0f} ms, first {latency[0]:.0f} ms")
print(f"success: {outcomes.count('success')}/{len(outcomes)}   saved in {run_dir}")
if live:
    live.close()
client.close()
env.close()
sys.exit("aborted" in outcomes)
