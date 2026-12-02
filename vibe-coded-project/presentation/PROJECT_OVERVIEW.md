# Project Goal & ML Overview

## Goal

Build a **reproducible, real-time multimodal desktop assistant** that maps webcam observations to OS macros while controlling false positives that plague hand-only gesture controllers.

## ML problem definition

We treat macro execution as a **two-stream multimodal supervised classification** task with temporal decision fusion:

1. **Hand stream** — multi-class classification of static 3D hand poses  
   \(x_h \in \mathbb{R}^{93} \rightarrow y_h \in \{\text{open\_palm}, \text{fist}, \text{peace}, \text{thumbs\_up}, \text{pinch}, \text{neutral}\}\)

2. **Face stream** — multi-class classification of discrete facial gestures  
   \(x_f \in \mathbb{R}^{56} \rightarrow y_f \in \{\text{neutral}, \text{eyebrow\_raise}, \text{left\_wink}, \text{right\_wink}, \text{mouth\_open}\}\)

3. **Fusion / control policy** — map \((y_h, y_f)\) (after temporal smoothing) to an action \(a\), subject to confidence thresholds, majority-vote consistency, cooldown, and re-arm constraints.

## Perception & representation learning (feature engineering)

- **Perception backend:** MediaPipe Tasks `HandLandmarker` and `FaceLandmarker` (`output_face_blendshapes=True`).
- **Hand features (93-D):** wrist-relative, max-norm normalized coordinates (63) + fingertip pairwise distances (15) + inner-joint angles via arccos (15). Aspect-ratio correction restores metric geometry from normalized landmarks.
- **Face features (56-D):** 52 ordered ARKit blendshape scores + Eye Aspect Ratios, Mouth Aspect Ratio, and normalized brow–eye distance.

These features are designed for **translation and scale invariance**, improving generalization across camera distance and framing.

## Models

| Family | Role |
|--------|------|
| Heuristic baseline | Non-parametric geometric / blendshape rules (scientific control) |
| Random Forest | Nonlinear ensemble baseline, strong tabular performance |
| RBF-SVM | Margin-based classifier with probabilistic outputs |
| PyTorch MLP | Lightweight neural net with BatchNorm + Dropout |

**Selection criterion:** Macro-F1 on stratified evaluation (seed = 42), with stratified 5-fold CV and an 80/20 holdout.

## Why this is “machine learning” (not just CV plumbing)

- Explicit **label spaces**, **feature vectors**, and **supervised objectives**
- **Baseline vs learned model** comparison
- Standardized metrics: accuracy, precision, recall, Macro-F1, confusion matrices, ROC/PR
- **Ablation** of decision policy (hand-only vs compound multimodal pairing) for false-trigger rate
- Reproducible training / synthetic data path for CI without a webcam

## System outcome

A runnable assistant (`./setup.sh` → `./run.sh`) that classifies gestures in real time, visualizes landmarks, and dispatches macros (with `dry_run` safety) using the trained or heuristic classifiers.
