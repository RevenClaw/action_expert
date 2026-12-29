#!/usr/bin/env bash
# Start the policy server in the active conda env. Extra options go to server/serve.py, e.g. --num-steps 5
#   tmux new -s action_expert        # so it keeps running after you log out (detach: Ctrl+b, then d)
#   conda activate action_expert_server && bash server/start.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
. server/env.sh
exec python -m server.serve --port "$AE_PORT" "$@"
