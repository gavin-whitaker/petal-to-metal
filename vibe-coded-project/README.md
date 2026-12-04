# Multimodal Gesture & Facial-Trigger Desktop Assistant

Real-time desktop macro assistant that classifies **hand poses** and **facial triggers** from a webcam, then fires OS shortcuts only when multimodal fusion rules agree. Built for a university Vibe Coding / Machine Learning course project.

## Why multimodal?

Single-stream webcam gesture controllers false-trigger during talking, typing, or resting a chin on a hand. This project treats macro execution as a **two-stream supervised classification + context-gating** problem:

1. **Hand stream** — static 3D poses from geometric features of 21 landmarks  
2. **Face stream** — intentional expressions from 52 ARKit blendshapes + mesh ratios  
3. **Fusion** — gated or compound rules + temporal smoothing + cooldown debounce

## Repository layout

```text
setup.sh / run.sh           # one-line bootstrap + live app
config/config.yaml          # classes, macros, thresholds, dry_run
scripts/download_models.py  # fetches MediaPipe .task assets
scripts/generate_synthetic_data.py
src/perception/             # MediaPipe Tasks tracker + features
src/models/                 # baseline, train, inference
src/engine/                 # fusion + safe executor
src/collect_data.py         # webcam CSV recorder
src/evaluate.py             # metrics, FP ablation, latency plots
src/app.py                  # live HUD application
tests/                      # headless unit + e2e tests
docs/                       # report + AI usage log templates
```

## Quick start (recommended)

From this directory (`vibe-coded-project/`):

```bash
./setup.sh   # creates .venv, installs deps, downloads MediaPipe models, trains
./run.sh     # launches the live webcam assistant
```

Teammates: clone the repo, `cd vibe-coded-project`, then run the same two commands.

Hand tracking/features follow the proven Gesture Assistant design: aspect-corrected 93-D landmarks, palm-axis heuristics, camera-index fallback, and re-arm debounce. Face expressions stay in the multimodal stream via MediaPipe Tasks `FaceLandmarker` blendshapes. Live mode defaults to the calibrated heuristics (`./run.sh --ml` or the Settings tab to switch to Random Forest, SVM, MLP, or custom models).

## Setup (manual)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py
```

## Synthetic data (headless / CI)

```bash
python scripts/generate_synthetic_data.py --n-per-class 120
```

Writes `data/raw/hand_features.csv` and `data/raw/face_features.csv` (mirrored under `data/synthetic/`).

## Collect real webcam data

```bash
python -m src.collect_data
```

- Keys `1–6` select hand class; `q/w/e/r/t` select face class  
- `SPACE` captures the current frame’s feature vector  
- Aim for ~150–200 samples per class across lighting / distance

## Train

```bash
python -m src.models.train
```

Trains Random Forest, RBF-SVM, and a 3-layer PyTorch MLP for each stream (seed=42, stratified 5-fold CV + 80/20 holdout). Best Macro-F1 model is saved under `models/trained/`.

## Evaluate

```bash
python -m src.evaluate
```

Produces accuracy / precision / recall / macro-F1 comparisons, confusion matrices, ROC/PR curves, false-positive ablation (hand-only vs multimodal), and latency plots in `results/`.

## Run the live assistant

```bash
./run.sh
# or: python -m src.app
```

Defaults (`config/config.yaml`):

- `fusion.mode: hand` — hand poses fire macros directly (no face unlock)  
- `executor.dry_run: true` — prints macros instead of sending keys  

Useful flags (passed through `./run.sh`):

- `--baseline` — force heuristic classifiers  
- `--live` — disable dry-run (real hotkeys via `pynput`)  
- Press `d` in the HUD to toggle dry-run; `ESC`/`q` to quit

### Example macros (hand mode)

| Hand pose | Action |
|-----------|--------|
| `open_palm` | volume up |
| `fist` | volume down |
| `peace` | play/pause |
| `thumbs_up` | next track |
| `pinch` | screenshot |

Set `fusion.mode: compound` if you want face+hand pairs instead (e.g. `peace` + `mouth_open` → play/pause). `mouth_open` usually tracks more reliably than `eyebrow_raise`.

## Tests

```bash
pytest -q
```

All tests are headless (synthetic features; no webcam required).

## Tech notes

- Uses **MediaPipe Tasks** (`HandLandmarker`, `FaceLandmarker` with `output_face_blendshapes=True`) — not deprecated `mp.solutions`.
- Hand features (~36-D): wrist-relative, scale-normalized distances + joint angles.  
- Face features (~56-D): 52 ordered blendshapes + EAR/MAR/brow ratios.

## Course docs

- [docs/PROJECT_REPORT_TEMPLATE.md](docs/PROJECT_REPORT_TEMPLATE.md)  
- [docs/AI_USAGE_LOG.md](docs/AI_USAGE_LOG.md)
