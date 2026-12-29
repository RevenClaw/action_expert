# Shared settings for setup.sh and start.sh. Override any of these by exporting it first.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export OPENPI_COMMIT="215abfb217dbac7d5f1273282331b9b1866c0479"
export OPENPI_DIR="$REPO_ROOT/third_party/openpi"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$REPO_ROOT/weights}"   # 12.4 GB of model weights go here
export AE_PORT="${AE_PORT:-4100}"                                   # the other project uses 4000
export PYTHONNOUSERSITE=1                                           # ignore packages in ~/.local
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"   # shared GPU: take memory as needed...
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.5}"   # ...and at most half (12 GB of the A30)
