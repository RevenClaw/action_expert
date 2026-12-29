# action_expert

A Franka Panda in MuJoCo picks up a red cube and places it in a bin. Later, π0.5 (`pi05_libero`) on the GPU server will command it.
The scene is built on LIBERO, so the robot, controller, front camera and wrist camera match what that model was trained with.

## Setup

```bash
conda create -n action_expert -c conda-forge --override-channels python=3.8 pip
conda activate action_expert && pip install -r requirements.txt
mkdir -p third_party && git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
git -C third_party/LIBERO checkout f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
git clone https://github.com/Physical-Intelligence/openpi.git third_party/openpi
git -C third_party/openpi checkout 215abfb217dbac7d5f1273282331b9b1866c0479
pip install -e third_party/openpi/packages/openpi-client
```

## Run

```bash
python scripts/check_scene.py                       # camera views -> outputs/cameras.png
python scripts/run_scripted.py --trials 5 --videos 1  # no model -> outputs/scripted_0.mp4
python -m pytest -q -p no:warnings tests
```

Policy server in control (two terminals):

```bash
python scripts/fake_policy_server.py --trials 3       # terminal 1: no model, port 4199
python scripts/run_policy.py --port 4199 --trials 3   # terminal 2: videos and results.jsonl -> outputs/fake_<time>/
```

Add `--live` to `run_policy.py` to watch in a window: side view, plus the two images the model receives. It runs at real speed and
shows the real waits for the server. Press `q` to stop.

Without `--port`, `run_policy.py` uses 4100, the local end of the tunnel to the real model. The fake server replays recorded
motions and can't see, so use the same `--seed`, `--trials` and `--replan-steps` on both sides. Try `--fault stall` to see an aborted run.

## Layout
- `sim/scene.py`: cube, bin, start positions, viewer camera, success rule. Shapes are in `sim/assets/`, the task in `sim/tasks/`.
- `sim/env.py`: `CubeBinEnv` with `reset()` and `step(action)`; the action and observation formats are documented there.
- `sim/scripted.py`: the scripted pick-and-place, which reads the true object positions.
- `sim/client.py`: talks to the policy server, with timeouts and reply checks. `sim/rollout.py`: runs one episode with it.
- `sim/fake_server.py`: the stand-in server.
- `scripts/profile_pipeline.py`: times each stage on this laptop. Findings and ideas are in `IMPROVEMENTS.md`.
- `third_party/`: LIBERO and openpi (client only), unmodified.

The front and wrist images are rotated 180° from robosuite's raw output, as in openpi's LIBERO client. This leaves them
mirrored left to right, which is what the model was trained on. The viewer image is not mirrored.
