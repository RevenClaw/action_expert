#!/usr/bin/env bash
# This project's own SSH tunnel: laptop port 4100 -> port 4100 on the GPU server. Leave it running; Ctrl+C closes it.
#   bash scripts/tunnel.sh [ssh-host] [port]
set -euo pipefail
HOST="${1:-iras-hub}"; PORT="${2:-4100}"
echo "tunnel: localhost:$PORT -> $HOST:$PORT (Ctrl+C to close)"
# -S none: never share a connection with another project's SSH session.
exec ssh -N -S none -o ExitOnForwardFailure=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
    -L "127.0.0.1:$PORT:127.0.0.1:$PORT" "$HOST"
