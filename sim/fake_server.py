"""A stand-in for the pi05_libero server: same messages and shapes, no model and no GPU.

It replays scripted actions recorded beforehand for known seeds. It can't see: it only works when the client uses the
same seeds and replan steps. It checks every request strictly and can misbehave on purpose.
"""
import threading
import time
import traceback

import numpy as np
import websockets.exceptions
import websockets.sync.server
from openpi_client import msgpack_numpy

from sim.env import IDLE

HORIZON = 10  # pi05_libero's action_horizon
FAULTS = ("none", "nan", "shape", "error", "stall", "disconnect")


def record_scripted(env, seeds, max_steps=300):
    """Actions of the scripted pick-and-place for each seed."""
    from sim.scripted import ScriptedPickPlace

    episodes = []
    for seed in seeds:
        env.seed(seed)
        obs, policy, actions, success = env.reset(), ScriptedPickPlace(), [], False
        while not success and len(actions) < max_steps:
            actions.append(policy.act(obs))
            obs, success = env.step(actions[-1])
        assert success, f"scripted run failed for seed {seed}"
        episodes.append(np.array(actions))
    return episodes


def check_request(obs):
    expected = {"observation/image", "observation/wrist_image", "observation/state", "prompt"}
    if set(obs) != expected:
        raise ValueError(f"expected keys {sorted(expected)}, got {sorted(obs)}")
    for key in ("observation/image", "observation/wrist_image"):
        image = obs[key]
        if image.shape != (224, 224, 3) or image.dtype != np.uint8:
            raise ValueError(f"{key} must be (224, 224, 3) uint8, got {image.shape} {image.dtype}")
        if image.std() < 1:
            raise ValueError(f"{key} is blank")
    if obs["observation/state"].shape != (8,) or not np.isfinite(obs["observation/state"]).all():
        raise ValueError(f"bad state {obs['observation/state']}")
    if not isinstance(obs["prompt"], str) or not obs["prompt"]:
        raise ValueError("prompt must be non-empty text")


class FakeServer:
    def __init__(self, episodes, port=0, replan_steps=5, latency_s=0.0, fault="none", fault_after=3):
        self.episodes, self.replan_steps, self.latency_s = episodes, replan_steps, latency_s
        self.fault, self.fault_after = fault, fault_after
        self.requests, self.last_request = 0, None
        self._episode, self._step, self._start = -1, 0, None
        self._stop = threading.Event()
        self._server = websockets.sync.server.serve(self._handle, "127.0.0.1", port, compression=None, max_size=None)
        self.port = self._server.socket.getsockname()[1]

    def _chunk(self, state):
        # The arm is back at its start pose: a new episode has begun.
        if self._start is None or (self._step > 0 and np.linalg.norm(state[:3] - self._start) < 0.01):
            self._episode, self._step = self._episode + 1, 0
            self._start = state[:3].copy() if self._start is None else self._start
        actions = self.episodes[self._episode % len(self.episodes)][self._step : self._step + HORIZON]
        self._step += self.replan_steps
        return np.vstack([actions, np.tile(IDLE, (HORIZON - len(actions), 1))])

    def _handle(self, ws):
        ws.send(msgpack_numpy.packb({"fake": True}))
        while True:
            try:
                obs = msgpack_numpy.unpackb(ws.recv())
                start = time.perf_counter()
                check_request(obs)
                self.requests, self.last_request = self.requests + 1, obs
                actions = self._chunk(obs["observation/state"])
                self._stop.wait(self.latency_s)
                if self.requests > self.fault_after:
                    if self.fault == "nan":
                        actions[2, 0] = np.nan
                    elif self.fault == "shape":
                        actions = actions[:, :5]
                    elif self.fault == "error":
                        raise RuntimeError("pretend model crash")
                    elif self.fault == "stall":
                        self._stop.wait()
                        return
                    elif self.fault == "disconnect":
                        return
                ws.send(msgpack_numpy.packb({"actions": actions, "server_timing": {"infer_ms": (time.perf_counter() - start) * 1000}}))
            except websockets.exceptions.ConnectionClosed:
                return
            except Exception:
                ws.send(traceback.format_exc())
                ws.close(1011, "Internal server error. Traceback included in previous frame.")
                return

    def serve_forever(self):
        self._server.serve_forever()

    def __enter__(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._server.shutdown()
