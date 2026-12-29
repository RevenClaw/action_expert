import pathlib
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from sim.client import PolicyClient, PolicyError, make_request
from sim.env import CubeBinEnv
from sim.fake_server import FakeServer, record_scripted
from sim.rollout import run_episode

SEEDS = (11, 12)


@pytest.fixture(scope="module")
def env():
    e = CubeBinEnv()
    yield e
    e.close()


@pytest.fixture(scope="module")
def episodes(env):
    return record_scripted(env, SEEDS)


def test_two_episodes_succeed_over_the_websocket(env, episodes):
    with FakeServer(episodes) as server:
        client = PolicyClient(port=server.port)
        for seed, actions in zip(SEEDS, episodes):
            env.seed(seed)
            before = server.requests
            r = run_episode(env, client, env.prompt)
            assert r["outcome"] == "success" and r["steps"] == len(actions)
            assert server.requests - before == int(np.ceil(len(actions) / 5))
        client.close()
        assert server.last_request["prompt"] == env.prompt


def test_wrong_scene_is_not_reported_as_success(env, episodes):
    """The fake server is blind, so replaying another seed's motion must end as a timeout."""
    with FakeServer(episodes[:1]) as server:
        client = PolicyClient(port=server.port)
        env.seed(17)
        r = run_episode(env, client, env.prompt)
        client.close()
    assert r["outcome"] == "timeout" and r["steps"] == 300


@pytest.mark.parametrize("fault,message", [
    ("nan", "NaN"), ("shape", "shape"), ("error", "pretend model crash"), ("stall", "no reply"), ("disconnect", "connection lost"),
])
def test_faults_abort_the_episode(env, episodes, fault, message):
    with FakeServer(episodes, fault=fault, fault_after=2) as server:
        client = PolicyClient(port=server.port, timeout=1.0)
        env.seed(SEEDS[0])
        start = time.time()
        r = run_episode(env, client, env.prompt)
        client.close()
    assert r["outcome"] == "aborted" and message in r["error"]
    assert r["steps"] == 10  # the two good chunks ran, nothing from the bad one
    assert time.time() - start < 15


def test_nothing_listening_gives_a_clear_error():
    with FakeServer([]) as server:
        port = server.port
    with pytest.raises(PolicyError, match="cannot connect"):
        PolicyClient(port=port, connect_timeout=2)


def test_bad_request_is_rejected(env, episodes):
    request = make_request(env.reset(), env.prompt)
    request["observation/image"] = request["observation/image"][:100]
    with FakeServer(episodes) as server:
        client = PolicyClient(port=server.port)
        with pytest.raises(PolicyError, match="224"):
            client.infer(request)
        client.close()


def test_fake_server_speaks_openpis_own_protocol(env, episodes):
    """openpi's unmodified client must be able to talk to it too."""
    env.seed(SEEDS[0])
    with FakeServer(episodes) as server:
        reply = WebsocketClientPolicy("127.0.0.1", server.port).infer(make_request(env.reset(), env.prompt))
    assert reply["actions"].shape == (10, 7)


class RecordingView:
    """Stands in for the live window, so this can be tested without a screen."""

    def __init__(self, stop_at=None):
        self.stopped, self.stop_at, self.steps, self.waits = False, stop_at, [], []

    def show(self, frame, step):
        self.steps.append(step)
        self.stopped = step == self.stop_at

    def waiting(self, frame, ms):
        self.waits.append(ms)
        time.sleep(0.005)


def test_live_view_gives_the_same_episode(env, episodes):
    with FakeServer(episodes, latency_s=0.05) as server:
        client = PolicyClient(port=server.port)
        env.seed(SEEDS[0])
        view = RecordingView()
        r = run_episode(env, client, env.prompt, live=view)
        client.close()
    assert r["outcome"] == "success" and r["steps"] == len(episodes[0])
    assert view.steps == list(range(1, r["steps"] + 1)) and max(view.waits) > 30


def test_closing_the_live_view_stops_and_faults_still_abort(env, episodes):
    for fault, view, outcome in (("none", RecordingView(stop_at=7), "stopped"), ("error", RecordingView(), "aborted")):
        with FakeServer(episodes, fault=fault, fault_after=2) as server:
            client = PolicyClient(port=server.port)
            env.seed(SEEDS[0])
            r = run_episode(env, client, env.prompt, live=view)
            client.close()
        assert r["outcome"] == outcome
