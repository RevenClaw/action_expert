"""Run one episode with a policy server in control."""
import collections
import threading
import time

import numpy as np

from sim.client import PolicyError, make_request


def video_frame(env, obs):
    side = env.render_viewer(512, 684)
    return np.hstack([side, np.vstack([obs["front_image"], obs["wrist_image"]])])[:, :928]


def _infer_live(client, request, min_steps, live, frame):
    """client.infer in a background thread, so the window keeps responding. Returns None if the user stops."""
    box = {}

    def work():
        try:
            box["reply"] = client.infer(request, min_steps=min_steps)
        except Exception as e:  # handed to the main thread below
            box["error"] = e

    thread, start = threading.Thread(target=work, daemon=True), time.perf_counter()
    thread.start()
    while thread.is_alive():
        live.waiting(frame, (time.perf_counter() - start) * 1000)
        if live.stopped:
            return None
    if "error" in box:
        raise box["error"]
    return box["reply"]


def run_episode(env, client, prompt, replan_steps=5, max_steps=300, on_frame=None, live=None):
    """Ask for a chunk, run its first replan_steps actions, ask again. The simulation waits while the server thinks.

    on_frame, if given, receives each video frame, so frames needn't be kept in memory.
    live, if given, is a sim.live.LiveView.
    result["outcome"] is "success", "timeout" (the policy ran but didn't finish), "aborted" (server trouble, not a policy
    failure) or "stopped" (the user closed the live window).
    """
    obs, plan = env.reset(), collections.deque()
    result = {"outcome": "timeout", "steps": 0, "latency_ms": [], "min_hand_cube_m": np.inf, "error": None}
    while result["steps"] < max_steps:
        if not plan:
            try:
                request = make_request(obs, prompt)
                if live:
                    reply = _infer_live(client, request, replan_steps, live, video_frame(env, obs))
                    if reply is None:
                        result["outcome"] = "stopped"
                        break
                else:
                    reply = client.infer(request, min_steps=replan_steps)
                actions, ms = reply
            except PolicyError as e:
                result.update(outcome="aborted", error=str(e))
                break
            result["latency_ms"].append(ms)
            plan.extend(actions[:replan_steps])
        obs, success = env.step(plan.popleft())
        result["steps"] += 1
        result["min_hand_cube_m"] = min(result["min_hand_cube_m"], float(np.linalg.norm(obs["state"][:3] - obs["cube_pos"])))
        if on_frame or live:
            frame = video_frame(env, obs)
            if on_frame:
                on_frame(frame)
            if live:
                live.show(frame, result["steps"])
        if success:
            result["outcome"] = "success"
            break
        if live and live.stopped:
            result["outcome"] = "stopped"
            break
    result["success_parts"] = env.success_parts()
    return result
