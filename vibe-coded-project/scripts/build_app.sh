#!/usr/bin/env bash
# Build "Multimodal Assistant.app" on macOS and optionally install to /Applications.
# Usage: scripts/build_app.sh [--no-install]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
APP_NAME="Multimodal Assistant.app"
cd "$ROOT"

echo "Rendering icon..."
QT_QPA_PLATFORM=offscreen "$PY" packaging/make_icon.py

echo "Running PyInstaller..."
"$PY" -m PyInstaller --noconfirm --clean \
  --distpath "$ROOT/dist" --workpath "$ROOT/build" packaging/MultimodalAssistant.spec

APP="$ROOT/dist/$APP_NAME"
echo "Ad-hoc signing..."
codesign --force --deep --sign - "$APP"

if [[ "${1:-}" != "--no-install" ]]; then
  pkill -f "$APP_NAME/Contents/MacOS" 2>/dev/null || true
  rm -rf "/Applications/$APP_NAME"
  ditto "$APP" "/Applications/$APP_NAME"
  echo "Installed to /Applications/$APP_NAME"
else
  echo "Built $APP"
fi
