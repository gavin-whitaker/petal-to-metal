# Multimodal Gesture & Facial-Trigger Assistant — Presentation Update

## 1. What the App Is
A **cross-platform (macOS + Windows) desktop assistant** built with **PySide6**, **MediaPipe Tasks**, **OpenCV**, and **PyTorch / scikit-learn** that turns real-time **hand gestures** and **facial expressions** from a standard webcam into customizable desktop shortcuts, media controls, app launches, and window-tiling macros.

It runs either as a **5-tab desktop dashboard + menu-bar / system-tray app** (`app/`) or as a lightweight **CLI** (`src/app.py`), with `dry_run` enabled by default so actions can be safely previewed before going live.

---

## 2. What It Contains

### Desktop App (`app/`)
- **Live Tab:** Real-time webcam preview with 21-point hand skeleton and full eyebrow-arch face overlay, live hand/face labels + confidence, handedness (`left`/`right`), hold-trigger progress bar, Start/Stop, Dry-Run toggle, Face Recalibrate button, and activity log.
- **Bindings Tab:** Rule table mapping `(hand gesture, hand side, face cue, trigger type) → macro` with enable checkboxes, add/edit/delete dialogs, and automatic duplicate/missing-macro conflict warnings.
- **Macros Tab:** Multi-step macro editor supporting `12` step types (`hotkey`, `press_key`, `type_text`, `media_key`, `open_app`, `open_url`, `delay_ms`, `window` tiling, `applescript`, `shell`, `notification`, `quit_assistant`), built-in `QKeySequenceEdit` shortcut recorder, OS app picker, and **Test Run**.
- **Gestures Tab:** Lists built-in + custom gestures, records `200` webcam frames after a 3-second countdown, and retrains the PyTorch `GestureMLP` in-app with a live progress bar and validation accuracy readout.
- **Settings Tab:** Camera index, fusion mode (`hand` vs. `compound`), heuristic vs. ML toggles, confidence/debounce/cooldown tuning, Launch at Login (`LaunchAgents` on macOS, `HKCU\...\Run` Registry on Windows), and OS Camera/Accessibility permissions.
- **System Tray / Menu Bar:** Single-instance lock (`QLocalServer`/`QLocalSocket`), Start/Stop camera, Open Dashboard, and Quit.

### Shared Core (`src/`) & Packaging (`packaging/`, `scripts/`)
- `src/profile.py`: Versioned `profile.json` persistence in `~/Library/Application Support/MultimodalAssistant` (macOS) or `%APPDATA%\MultimodalAssistant` (Windows).
- `src/engine/triggers.py`: `TriggerEngine` with `tap`, `hold`, `combo` (A → B within T seconds), `left`/`right`/`any` hand filter, face-cue gating, and tap-deferral conflict resolution.
- `src/engine/macros.py`: Cross-platform async `MacroRunner` (including AppleScript/AppKit window tiling on macOS and `user32.dll` `MoveWindow` tiling on Windows).
- `src/models/custom_gestures.py`: `SampleStore` + `retrain_custom_hand_model()` with horizontal mirror augmentation.
- `packaging/MultimodalAssistant.spec`, `scripts/build_app.sh` (macOS `.app`), `scripts/build_app.ps1` (Windows `.exe`).

---

## 3. Numbers for Your ML Presentation

### Feature Engineering & Classes
| Stream | Input Landmarks / Signals | Feature Vector | Target Classes |
| :--- | :--- | :--- | :--- |
| **Hand** | 21 3D MediaPipe landmarks | **93-D** (63 normalized coords + 15 pairwise distances + 15 joint angles; translation & scale invariant) | **6 built-in** (`open_palm`, `fist`, `peace`, `thumbs_up`, `pinch`, `neutral`) + custom user gestures |
| **Face** | 478 MediaPipe landmarks + 52 blendshapes | **56-D** (52 ARKit blendshapes + 4 geometric ratios: `ear_l`, `ear_r`, `mar`, `brow_eye` using 5-point brow arches) | **5 classes** (`neutral`, `eyebrow_raise`, `left_wink`, `right_wink`, `mouth_open`) |

### Model & Evaluation Metrics (from `results/evaluation_summary.json` & `models/trained/train_summary.json`)
- **Dataset (Synthetic Baseline):** `240` hand rows (`40` per class × 6) and `200` face rows (`40` per class × 5), `80/20` train/test split, `5`-fold stratified CV.
- **Hand Rule Baseline (`HeuristicHandClassifier`):**
  - Accuracy: **96.39%** (`0.9639`)
  - Precision: **96.95%** (`0.9695`)
  - Recall: **96.39%** (`0.9639`)
  - Macro-F1: **96.32%** (`0.9632`)
- **Hand ML Models (`RandomForest`, `SVM-RBF`, `GestureMLP`):**
  - 5-fold CV Macro-F1: **1.00** | Test Accuracy: **1.00** | Test Macro-F1: **1.00** *(on synthetic data)*
- **Face Rule Baseline & ML Models (`RandomForest`, `SVM-RBF`, `GestureMLP`):**
  - 5-fold CV Macro-F1: **1.00** | Test Accuracy: **1.00** | Test Macro-F1: **1.00** *(on synthetic data)*
- **Multimodal False-Positive Ablation (60 distractor frames: active hand + neutral face):**
  - Hand-only false triggers: **2 / 60 (3.33%)**
  - Multimodal (hand + face) false triggers: **0 / 60 (0.00%)**
  - False-trigger reduction: **100%**
- **Temporal Debouncing:** `5` of `7` frames agreement (`window_size=7`, `consistency_threshold=5`), `1.0s` cooldown.
- **Latency & Live Optimization:**
  - Saved `evaluate.py` single-sample Random Forest benchmark: `158.9 ms` (hand) + `154.6 ms` (face) + `0.09 ms` (fusion) = **3.19 est. FPS**.
  - Live-app fixes implemented: calibrated heuristic defaults (`prefer_hand_baseline: true`, `prefer_face_baseline: true`), `n_jobs=1` on loaded sklearn models, `detect_max_dim=640` downscaling before MediaPipe, 15-frame resting-face calibration, and 5-frame face smoothing.
- **Automated Tests:** **23 / 23** `pytest` unit & pipeline tests passing.

---

## 4. Suggested Slide Additions
1. **Desktop App Demo Slide:** Screenshot of the 5-tab PySide6 dashboard (Live + Bindings + Gestures) showing that the project evolved from a CLI prototype into an installable macOS/Windows desktop app.
2. **Eyebrow & Live-Speed Fix Slide:** Contrast the synthetic RF bottleneck (`~3.2 FPS` and missed real-webcam eyebrow raises) with the calibrated 5-point brow-arch heuristic + `640px` downscaling + custom in-app MLP retraining.
