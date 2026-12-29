#!/usr/bin/env bash
# Check this machine, install everything the policy server needs into the ACTIVE conda env, fetch the model, test it.
# No sudo. Safe to re-run: finished steps are quick the second time.
#
#   conda create -n action_expert_server python=3.11 -y && conda activate action_expert_server
#   bash server/setup.sh --check        # only look, change nothing
#   bash server/setup.sh                # check, install, download 12.4 GB of weights, test on the GPU
#
# Options: --skip-weights  don't download the model (no real test at the end)
#          --cpu           allow a machine without a GPU; tests a tiny dummy model instead (implies --skip-weights)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
. server/env.sh

CHECK_ONLY=0; WEIGHTS=1; CPU=0
for arg in "$@"; do
    case "$arg" in
        --check) CHECK_ONLY=1 ;;
        --skip-weights) WEIGHTS=0 ;;
        --cpu) CPU=1; WEIGHTS=0 ;;
        *) sed -n '2,12p' "$0"; exit 2 ;;
    esac
done

BAD=0
ok()   { echo "  [ok]   $*"; }
warn() { echo "  [warn] $*"; }
bad()  { echo "  [FAIL] $*"; BAD=$((BAD + 1)); }

echo "== 1. Checks"
[ "$(uname -sm)" = "Linux x86_64" ] && ok "Linux x86_64" || bad "needs Linux x86_64, this is $(uname -sm)"

if [ -z "${CONDA_PREFIX:-}" ]; then
    bad "no conda env is active. Run: conda create -n action_expert_server python=3.11 -y && conda activate action_expert_server"
elif [ "${CONDA_DEFAULT_ENV:-}" = "base" ]; then
    bad "the active env is 'base'. Use a separate one so nothing else on the server is affected"
elif [ ! -x "$CONDA_PREFIX/bin/python" ]; then
    bad "env '${CONDA_DEFAULT_ENV:-}' has no Python. Run: conda install python=3.11 -y"
else
    PYV="$("$CONDA_PREFIX/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
    [ "$PYV" = "3.11" ] && ok "conda env '$CONDA_DEFAULT_ENV' with Python $PYV" || bad "env '$CONDA_DEFAULT_ENV' has Python $PYV, needs 3.11"
fi
PY="${CONDA_PREFIX:-/nonexistent}/bin/python"

command -v git >/dev/null && ok "git" || bad "git is missing (conda install -c conda-forge git)"
command -v gcc >/dev/null && ok "gcc" || warn "gcc not found; needed only if a package has to be compiled (conda install -c conda-forge gcc)"
command -v tmux >/dev/null && ok "tmux" || warn "tmux not found; without it the server stops when you log out"

for site in https://github.com https://pypi.org/simple/uv/ https://storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json; do
    if curl -sfIL -m 15 -o /dev/null "$site"; then ok "can reach $(echo "$site" | cut -d/ -f3)"; else bad "can't reach $(echo "$site" | cut -d/ -f3)"; fi
done

need_disk() { # path, GB, what
    local dir="$1"; while [ ! -d "$dir" ]; do dir="$(dirname "$dir")"; done
    local free; free="$(df -PBG "$dir" | awk 'NR==2 {sub("G", "", $4); print $4}')"
    [ "$free" -ge "$2" ] && ok "$3: ${free} GB free (needs about $2)" || bad "$3: only ${free} GB free at $dir, needs about $2"
}
[ -n "${CONDA_PREFIX:-}" ] && need_disk "$CONDA_PREFIX" 25 "packages and pip cache"
if [ "$WEIGHTS" = 1 ] && [ ! -d "$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_libero/params" ]; then
    need_disk "$OPENPI_DATA_HOME" 15 "model weights (OPENPI_DATA_HOME=$OPENPI_DATA_HOME)"
fi

if [ "$CPU" = 1 ]; then
    warn "--cpu: skipping the GPU checks"
elif ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
    bad "nvidia-smi doesn't work: no NVIDIA GPU or driver (use --cpu to test without one)"
else
    DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
    [ "${DRIVER%%.*}" -ge 525 ] && ok "NVIDIA driver $DRIVER" || bad "NVIDIA driver $DRIVER is too old for CUDA 12 (needs 525 or newer)"
    nvidia-smi --query-gpu=index,name,memory.free,memory.total,mig.mode.current --format=csv,noheader | sed 's/^/         GPU /'
    FREE="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sort -n | tail -1)"
    [ "$FREE" -ge 10000 ] && ok "a GPU has ${FREE} MiB free (the model needs about 10000)" || warn "most free GPU memory is ${FREE} MiB, the model needs about 10000. Installing is fine; the test must wait until it's free"
    [ -z "${LD_LIBRARY_PATH:-}" ] || warn "LD_LIBRARY_PATH is set; if JAX can't find the GPU later, try again with: unset LD_LIBRARY_PATH"
fi

if (exec 3<>"/dev/tcp/127.0.0.1/$AE_PORT") 2>/dev/null; then
    warn "port $AE_PORT is already in use (our server running, or someone else's). Set AE_PORT to use another"
else
    ok "port $AE_PORT is free"
fi

if [ "$BAD" -gt 0 ]; then echo "$BAD check(s) failed. Fix them and run this again. Nothing was installed."; exit 1; fi
if [ "$CHECK_ONLY" = 1 ]; then echo "All required checks passed. Nothing was installed (--check)."; exit 0; fi

echo "== 2. openpi source, at the pinned commit"
if [ "$(git -C "$OPENPI_DIR" rev-parse HEAD 2>/dev/null || true)" != "$OPENPI_COMMIT" ] || [ ! -f "$OPENPI_DIR/uv.lock" ]; then
    mkdir -p "$OPENPI_DIR"
    [ -d "$OPENPI_DIR/.git" ] || { git init -q "$OPENPI_DIR"; git -C "$OPENPI_DIR" remote add origin https://github.com/Physical-Intelligence/openpi.git; }
    git -C "$OPENPI_DIR" fetch -q --depth 1 origin "$OPENPI_COMMIT"
    git -C "$OPENPI_DIR" sparse-checkout disable 2>/dev/null || true
    git -C "$OPENPI_DIR" -c advice.detachedHead=false checkout -q "$OPENPI_COMMIT"
fi
ok "openpi $(git -C "$OPENPI_DIR" rev-parse --short HEAD)"

echo "== 3. Python packages (several GB the first time)"
"$PY" -m pip install -q "uv>=0.8,<1"
UV="$PY -m uv"
REQ="$(mktemp)"; trap 'rm -f "$REQ"' EXIT
# The exact versions openpi's authors locked. The list is complete, hence --no-deps.
$UV export -q --project "$OPENPI_DIR" --frozen --no-dev --no-hashes --no-emit-workspace -o "$REQ"
# openpi's lerobot dependency needs GIT_LFS_SKIP_SMUDGE, otherwise git tries to fetch large test files.
GIT_LFS_SKIP_SMUDGE=1 $UV pip install --python "$PY" --no-deps -r "$REQ"
$UV pip install -q --python "$PY" --no-deps -e "$OPENPI_DIR/packages/openpi-client" -e "$OPENPI_DIR"
ok "packages installed in $CONDA_PREFIX"

echo "== 4. Does JAX see the GPU?"
if [ "$CPU" = 1 ]; then
    JAX_PLATFORMS=cpu "$PY" -c "import jax, openpi.models.pi0; print('  [ok]   JAX', jax.__version__, 'on CPU')"
else
    "$PY" -c "
import jax, openpi.models.pi0
gpus = [d for d in jax.devices() if d.platform == 'gpu']
assert gpus, 'JAX found no GPU'
print('  [ok]   JAX', jax.__version__, 'sees', gpus[0].device_kind)"
fi

if [ "$WEIGHTS" = 1 ]; then
    echo "== 5. Model weights (12.4 GB the first time)"
    "$PY" -m server.download
    echo "== 6. Test: load the model and predict from saved camera images"
    if "$PY" -m server.gpu; then
        "$PY" -m server.benchmark --calls 20 --steps 10
    else
        warn "skipped, the GPU is busy. Later run: bash server/start.sh"
    fi
elif [ "$CPU" = 1 ]; then
    echo "== 5. Test with the tiny dummy model"
    JAX_PLATFORMS=cpu "$PY" -m server.benchmark --dummy --calls 5 --steps 10
fi
echo "Done. Start the server with: bash server/start.sh"
