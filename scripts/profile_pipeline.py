"""Time every stage of the pipeline that runs on this laptop (the model's own time is not included).

    python scripts/profile_pipeline.py
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
from openpi_client import msgpack_numpy

from sim.client import PolicyClient, make_request
from sim.env import FRONT, IDLE, WRIST, CubeBinEnv
from sim.fake_server import FakeServer

env = CubeBinEnv()
obs = env.reset()


def report(name, fn, n=100):
    fn()
    ms = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ms.append((time.perf_counter() - t) * 1000)
    print(f"{name:44s} median {np.median(ms):7.2f} ms   p95 {np.percentile(ms, 95):7.2f} ms", flush=True)


request = make_request(obs, env.prompt)
packed = msgpack_numpy.packb(request)
reply = msgpack_numpy.packb({"actions": np.zeros((10, 7))})
report("one env.step (physics + both cameras)", lambda: env.step(IDLE))
report("  render front camera", lambda: env.sim.render(camera_name=FRONT, height=256, width=256))
report("  render wrist camera", lambda: env.sim.render(camera_name=WRIST, height=256, width=256))
report("  viewer frame (video only)", lambda: env.render_viewer(512, 684), 30)
report("resize both images, build request", lambda: make_request(obs, env.prompt))
report("pack request", lambda: msgpack_numpy.packb(request))
report("unpack reply", lambda: msgpack_numpy.unpackb(reply))
with FakeServer([np.tile(IDLE, (5000, 1))]) as server:
    client = PolicyClient(port=server.port)
    report("round trip on this laptop, no model", lambda: client.infer(request))
    client.close()
print(f"request {len(packed) / 1000:.0f} kB, reply {len(reply) / 1000:.1f} kB")
env.close()
