"""Client for a pi05_libero policy server. Uses openpi's websocket message format, plus timeouts and reply checks."""
import time

import numpy as np
import websockets.exceptions
import websockets.sync.client
from openpi_client import image_tools, msgpack_numpy

DEFAULT_PORT = 4100  # local end of this project's own SSH tunnel
MODEL_IMAGE_SIZE = 224
ACTION_DIM = 7


class PolicyError(RuntimeError):
    """The server is unreachable, too slow, reported an error or sent an unusable reply."""


def make_request(obs, prompt):
    """CubeBinEnv observation -> the inputs a pi05_libero server requires.

    The server rejects requests without the state, but this model ignores it: its config sets discrete_state_input=False.
    """
    size = (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE)
    return {
        "observation/image": image_tools.convert_to_uint8(image_tools.resize_with_pad(obs["front_image"], *size)),
        "observation/wrist_image": image_tools.convert_to_uint8(image_tools.resize_with_pad(obs["wrist_image"], *size)),
        "observation/state": np.asarray(obs["state"]),
        "prompt": str(prompt),
    }


class PolicyClient:
    def __init__(self, host="localhost", port=DEFAULT_PORT, timeout=10.0, first_timeout=180.0, connect_timeout=10.0):
        """first_timeout is long because the real model compiles during its first request."""
        self.timeout, self._next_timeout = timeout, first_timeout
        uri = f"ws://{host}:{port}"
        try:
            self._ws = websockets.sync.client.connect(uri, compression=None, max_size=None, open_timeout=connect_timeout)
            self.metadata = msgpack_numpy.unpackb(self._ws.recv(timeout=connect_timeout))
        except (OSError, EOFError, TimeoutError, websockets.exceptions.WebSocketException) as e:
            raise PolicyError(f"cannot connect to {uri}: {e!r}. Is the server running, and the SSH tunnel open?") from e

    def infer(self, request, min_steps=1):
        """Returns (actions of shape (steps, 7), round trip in ms)."""
        start = time.perf_counter()
        try:
            self._ws.send(msgpack_numpy.packb(request))
            reply = self._ws.recv(timeout=self._next_timeout)
        except TimeoutError as e:
            self.close()  # a late reply must not be taken for the answer to a later request
            raise PolicyError(f"no reply within {self._next_timeout:.0f} s") from e
        except (OSError, websockets.exceptions.WebSocketException) as e:
            raise PolicyError(f"connection lost: {e!r}") from e
        self._next_timeout = self.timeout
        if isinstance(reply, str):  # openpi sends its error traceback as text
            raise PolicyError(f"server error:\n{reply}")
        actions = np.asarray(msgpack_numpy.unpackb(reply).get("actions"))
        if actions.ndim != 2 or actions.shape[1] != ACTION_DIM or len(actions) < min_steps:
            raise PolicyError(f"expected at least {min_steps} x {ACTION_DIM} actions, got shape {actions.shape}")
        if not np.isfinite(actions).all():
            raise PolicyError("actions contain NaN or infinity")
        return actions, (time.perf_counter() - start) * 1000

    def close(self):
        self._ws.close()
