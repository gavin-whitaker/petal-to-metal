#!/usr/bin/env bash
# One-liner bootstrap from inside vibe-coded-project/
# Usage: ./setup.sh
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/download_models.py

if [[ ! -f data/raw/hand_features.csv || ! -f data/raw/face_features.csv ]]; then
  python scripts/generate_synthetic_data.py --n-per-class 120
fi

python -m src.models.train

cat <<'EOF'

Setup complete.

Run the desktop app:
  ./run_app.sh

Run the CLI:
  ./run.sh

Other useful commands (venv already activated in new shells via: source .venv/bin/activate):
  python -m src.collect_data
  python -m src.evaluate
  pytest -q
EOF
