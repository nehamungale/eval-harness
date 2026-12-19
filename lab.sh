#!/usr/bin/env bash
# Local eval lab. Binds 127.0.0.1 only.
#   ./lab.sh                 # http://127.0.0.1:8766
#   PORT=9000 ./lab.sh
set -euo pipefail
cd "$(dirname "$0")"
PORT="${PORT:-8766}"
exec python3 -m eval_lab serve --port "$PORT"
