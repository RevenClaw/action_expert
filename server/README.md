# Policy server (A30)

Serves Physical Intelligence's `pi05_libero`. It shares nothing with the other VLA project except the GPU: own env, openpi copy,
weights folder (`weights/`), port (4100) and tunnel.

## Install, once, on the server
```bash
git clone <this repo> action_expert && cd action_expert
conda create -n action_expert_server python=3.11 -y
conda activate action_expert_server
bash server/setup.sh --check     # looks only, changes nothing
bash server/setup.sh             # installs, downloads 12.4 GB, tests on the GPU
```
To put the weights on another disk, run `export OPENPI_DATA_HOME=/big/disk/action_expert` before `setup.sh` and `start.sh`.

## Run
```bash
# on the server
tmux new -s action_expert
conda activate action_expert_server && bash server/start.sh      # wait for READY; detach with Ctrl+b, then d

# on the laptop, two terminals
bash scripts/tunnel.sh
conda activate action_expert && python scripts/run_policy.py --trials 3 --live
```
The server refuses to start if no GPU has 10 GB free, and it never stops anyone else's job. Stop ours with Ctrl+C in tmux.

## Measure and tune
```bash
. server/env.sh && python -m server.benchmark                    # time at 10, 5, 2 and 1 denoising steps (stop the server first)
bash server/start.sh --num-steps 5 --max-token-len 32            # try faster settings
```
Log results in `IMPROVEMENTS.md`.

## If something fails
- **JAX found no GPU:** `unset LD_LIBRARY_PATH`, then run `setup.sh` again.
- **Out of GPU memory:** someone else started a job, or raise the cap with `export XLA_PYTHON_CLIENT_MEM_FRACTION=0.7`.
- **Port in use:** `export AE_PORT=4101` on the server, `bash scripts/tunnel.sh iras-hub 4101` and `--port 4101` on the laptop.
- **Weights look incomplete:** delete the folder it names and run `setup.sh` again.
