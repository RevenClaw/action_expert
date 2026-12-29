"""Serve pi05_libero over a websocket, in the format scripts/run_policy.py expects. Start it with server/start.sh.

It listens on this machine only (127.0.0.1): the laptop connects through its own SSH tunnel.
"""
import argparse
import logging
import os
import socket
import time

from server import gpu


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=4100)
    p.add_argument("--num-steps", type=int, default=10, help="denoising steps: fewer is faster, but check the success rate")
    p.add_argument("--max-token-len", type=int, help="text length incl. padding (default 200); 32 is enough for our prompts")
    p.add_argument("--dummy", action="store_true", help="tiny random model, for testing the connection without a GPU")
    return p.parse_args()


def main():
    a = parse()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    with socket.socket() as s:  # find out now, not after a minute of loading
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", a.port))
        except OSError:
            raise SystemExit(f"port {a.port} is already in use. Is our server running already? Otherwise set AE_PORT.")
    if not a.dummy:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu.pick()

    # Imported only now, because JAX reads the GPU choice when it loads.
    import jax
    from openpi.serving import websocket_policy_server

    from server import policy as policies

    if not a.dummy and jax.default_backend() != "gpu":
        raise SystemExit("JAX can't use the GPU. Run: bash server/setup.sh --check")
    policy = policies.load(a.num_steps, a.max_token_len, a.dummy)
    start = time.time()
    for request in policies.sample_requests()[:2]:  # compile before anyone connects, so the first real request is fast
        policies.check_reply(policy.infer(request))
    logging.info("compiled and tested in %.0f s", time.time() - start)

    metadata = {"model": "dummy" if a.dummy else "pi05_libero", "num_steps": a.num_steps, "max_token_len": a.max_token_len or 200}
    logging.info("READY on 127.0.0.1:%d %s", a.port, metadata)
    websocket_policy_server.WebsocketPolicyServer(policy, host="127.0.0.1", port=a.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("stopped")
