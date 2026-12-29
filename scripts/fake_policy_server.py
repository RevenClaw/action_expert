"""Start the fake policy server (no model, no GPU). It listens on this laptop only.

    python scripts/fake_policy_server.py --trials 3
    python scripts/run_policy.py --port 4199 --trials 3      # in a second terminal
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from sim.env import CubeBinEnv
from sim.fake_server import FAULTS, FakeServer, record_scripted

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, default=4199, help="not 4100, which is for the real model's tunnel")
p.add_argument("--trials", type=int, default=3, help="how many episodes to prepare")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--replan-steps", type=int, default=5)
p.add_argument("--latency-ms", type=float, default=130)
p.add_argument("--fault", choices=FAULTS, default="none")
p.add_argument("--fault-after", type=int, default=3, help="good replies before the fault")
a = p.parse_args()

env = CubeBinEnv()
episodes = record_scripted(env, range(a.seed, a.seed + a.trials))
env.close()
server = FakeServer(episodes, a.port, a.replan_steps, a.latency_ms / 1000, a.fault, a.fault_after)
print(f"FAKE server ready on localhost:{server.port} ({a.trials} episodes, seeds from {a.seed}, fault: {a.fault})", flush=True)
try:
    server.serve_forever()
except KeyboardInterrupt:
    pass
