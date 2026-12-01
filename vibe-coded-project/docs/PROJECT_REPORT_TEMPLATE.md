# Project Report — Multimodal Gesture & Facial-Trigger Desktop Assistant

**Course:** Vibe Coding / Machine Learning  
**Team:** _[names]_  
**Date:** _[YYYY-MM-DD]_

## 1. Problem & Motivation

Webcam gesture controllers often fire macros during ordinary activity (talking, typing, resting a chin on a hand) and offer a limited command vocabulary. We frame desktop macro execution as a **two-stream multimodal supervised classification and context-gating problem**: a hand-pose classifier and a facial-trigger classifier whose outputs are fused so intentional combinations (or an explicit facial “unlock”) are required before OS actions run.

## 2. System Overview

- **Perception:** MediaPipe Tasks `HandLandmarker` + `FaceLandmarker` (`output_face_blendshapes=True`).
- **Features:** ~36-D scale-/translation-invariant hand geometry; ~56-D face blendshapes + EAR/MAR/brow ratios.
- **Models:** Rule-based heuristic baseline vs Random Forest / RBF-SVM / PyTorch MLP (best Macro-F1 retained per stream).
- **Fusion:** Gated (face unlock) or compound (hand+face pair) modes with sliding-window smoothing and cooldown debounce.
- **Execution:** `pynput` hotkeys with `dry_run` safety toggle.

```text
Webcam → Tracker → Features → Hand/Face Models → Fusion → Executor (+ HUD)
```

## 3. AI Tool Usage

We used an AI coding agent to scaffold the repository, implement MediaPipe Tasks wrappers, training/evaluation pipelines, and documentation. Human review focused on API correctness (Tasks vs deprecated `mp.solutions`), fusion safety defaults (`dry_run: true`), and metric validity on synthetic vs real data. See [AI_USAGE_LOG.md](AI_USAGE_LOG.md) for prompt-level detail.

## 4. Results & Evaluation

_Fill after running `python -m src.evaluate` on your collected dataset._

| Stream / System | Accuracy | Precision | Recall | Macro-F1 |
|-----------------|----------|-----------|--------|----------|
| Hand baseline   |          |           |        |          |
| Hand best ML    |          |           |        |          |
| Face baseline   |          |           |        |          |
| Face best ML    |          |           |        |          |

**False-positive ablation (distractor sequences):**

| System | False trigger rate |
|--------|--------------------|
| Hand-only |  |
| Multimodal (gated) |  |
| Relative reduction |  |

**Latency:** mean hand infer _ ms; face _ ms; est. end-to-end _ FPS.

Plots: `results/confusion_matrix_hand.png`, `confusion_matrix_face.png`, `model_comparison.png`, `latency_breakdown.png`.

## 5. Limitations & Lessons Learned

- Synthetic CSVs validate pipelines but do not replace a multi-person, multi-lighting webcam corpus.
- Static poses only — dynamic gestures / temporal CNNs were out of scope.
- OS hotkeys differ across platforms; screenshot binding defaults to macOS.
- Lesson: multimodal gating cuts accidental triggers more than raising a unimodal confidence threshold alone.

## 6. Reproducibility

```bash
pip install -r requirements.txt
python scripts/download_models.py
python scripts/generate_synthetic_data.py   # or collect real data
python -m src.models.train
python -m src.evaluate
pytest -q
python -m src.app
```
