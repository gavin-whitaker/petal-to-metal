#!/usr/bin/env bash
# Launch the live assistant (assumes ./setup.sh already succeeded).
# Usage: ./run.sh [--baseline] [--live] [...args passed to src.app]
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -d .venv ]]; then
  echo "Missing .venv — run ./setup.sh first" >&2
  exit 1
fi

# shellcheck disable=SC1091
source .venv/bin/activate
exec python -m src.app "$@"
