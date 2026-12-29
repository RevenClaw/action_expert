"""Record a few real requests from the simulation, so the server can be tested without the laptop.

    python scripts/make_server_samples.py      # -> server/samples/requests.npz
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np

import sim
from sim.client import make_request
from sim.env import CubeBinEnv
from sim.scripted import ScriptedPickPlace

env, requests = CubeBinEnv(), []
for seed in (0, 1):
    env.seed(seed)
    obs, policy = env.reset(), ScriptedPickPlace()
    for t in range(121):
        if t % 40 == 0:
            requests.append(make_request(obs, env.prompt))
        obs, _ = env.step(policy.act(obs))
out = sim.ROOT / "server" / "samples" / "requests.npz"
np.savez_compressed(
    out,
    front=np.stack([r["observation/image"] for r in requests]),
    wrist=np.stack([r["observation/wrist_image"] for r in requests]),
    state=np.stack([r["observation/state"] for r in requests]),
    prompt=env.prompt,
)
print(f"{len(requests)} requests -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
env.close()
