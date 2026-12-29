"""Time the model on this machine and see how much the actions change with fewer denoising steps.

    . server/env.sh && python -m server.benchmark                          # 10, 5, 2 and 1 steps
    . server/env.sh && python -m server.benchmark --max-token-len 32       # with shorter text padding
Stop our server first: both don't fit on the GPU together.
"""
import argparse
import os
import time

from server import gpu

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--steps", type=int, nargs="+", default=[10, 5, 2, 1])
p.add_argument("--calls", type=int, default=100)
p.add_argument("--max-token-len", type=int)
p.add_argument("--save", help="write the actions to this .npz file")
p.add_argument("--compare", help="compare with a file written by --save, e.g. before and after --max-token-len")
p.add_argument("--dummy", action="store_true")
a = p.parse_args()
if not a.dummy:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu.pick()

import jax  # noqa: E402  (after choosing the GPU)
import numpy as np  # noqa: E402

from server import policy as policies  # noqa: E402

if not a.dummy and jax.default_backend() != "gpu":
    raise SystemExit("JAX can't use the GPU")
start = time.time()
policy, requests = policies.load(max_token_len=a.max_token_len, dummy=a.dummy), policies.sample_requests()
print(f"loaded in {time.time() - start:.0f} s")
# The same starting noise everywhere, so differences come only from the setting being tested.
noise = np.random.default_rng(0).standard_normal((len(requests), 10, 32)).astype(np.float32)
actions, medians = {}, {}
for steps in a.steps:
    policy._sample_kwargs = {"num_steps": steps}
    actions[steps] = np.stack([policies.check_reply(policy.infer(r, noise=n)) for r, n in zip(requests, noise)])  # also warms up
    ms = []
    for i in range(a.calls):
        t = time.perf_counter()
        policy.infer(requests[i % len(requests)], noise=noise[i % len(requests)])  # returns numpy, so the GPU has finished
        ms.append((time.perf_counter() - t) * 1000)
    medians[steps] = np.median(ms)
    line = f"{steps:3d} steps: median {medians[steps]:6.1f} ms   p95 {np.percentile(ms, 95):6.1f} ms"
    if steps != a.steps[0]:
        line += f"   mean action change vs {a.steps[0]} steps: {np.abs(actions[steps] - actions[a.steps[0]]).mean():.4f}"
    print(line, flush=True)
if len(a.steps) > 1:
    slope, fixed = np.polyfit(list(medians), list(medians.values()), 1)
    print(f"split: about {fixed:.0f} ms fixed (images, text, overhead) + {slope:.1f} ms per denoising step")
if a.save:
    np.savez(a.save, **{str(k): v for k, v in actions.items()})
if a.compare:
    with np.load(a.compare) as old:
        for steps in actions:
            if str(steps) in old:
                print(f"{steps:3d} steps vs {a.compare}: largest action change {np.abs(actions[steps] - old[str(steps)]).max():.5f}")
if not a.dummy:
    print(f"peak GPU memory: {jax.local_devices()[0].memory_stats()['peak_bytes_in_use'] / 1e9:.1f} GB")
