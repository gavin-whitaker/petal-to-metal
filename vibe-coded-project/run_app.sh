#!/usr/bin/env bash
# Launch the Multimodal Assistant desktop app from source (macOS/Linux).
set -euo pipefail

cd "$(dirname "$0")"
if [[ ! -d .venv ]]; then
  echo "Missing .venv — run ./setup.sh first" >&2
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate
exec python -m app "$@"
