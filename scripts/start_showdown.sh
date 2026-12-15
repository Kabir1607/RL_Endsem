#!/usr/bin/env bash
# Start the local Showdown server (foreground). Port: first argument, else $SHOWDOWN_PORT, else 8000.
# Python code reads the same SHOWDOWN_PORT variable (vgc/config.py), so export it for both.
# Restart the server before each batch of runs: orphaned battles from killed processes stay open.
set -euo pipefail
cd "$(dirname "$0")/../pokemon-showdown"
PORT="${1:-${SHOWDOWN_PORT:-8000}}"
if ! cmp -s ../showdown-custom-formats.ts config/custom-formats.ts; then
  echo "custom format changed: copying and rebuilding"
  cp ../showdown-custom-formats.ts config/custom-formats.ts
  node build
fi
exec node pokemon-showdown start "$PORT" --no-security
