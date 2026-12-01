#!/usr/bin/env python3
"""Generate realistic synthetic hand/face feature CSVs for headless testing."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Keep in sync with src/perception/features.py
HAND_FEATURE_DIM = 36
FACE_FEATURE_DIM = 56
BLENDSHAPE_DIM = 52

HAND_CLASSES = ["open_palm", "fist", "peace", "thumbs_up", "pinch", "neutral"]
FACE_CLASSES = ["neutral", "eyebrow_raise", "left_wink", "right_wink", "mouth_open"]

# Canonical ARKit-style blendshape order used across the project
BLENDSHAPE_NAMES = [
    "_neutral",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
]


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _hand_prototype(label: str) -> np.ndarray:
    """Build a class-conditional mean hand feature vector (distances + angles)."""
    # First 15 dims: pairwise distances; last 15: joint angles (cosines in [-1,1])
    # Extra 6 dims pad geometric summaries for ~36 total.
    dist = np.full(15, 0.55, dtype=np.float64)
    angles = np.full(15, 0.85, dtype=np.float64)
    extras = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)

    if label == "open_palm":
        dist[:] = 0.85
        angles[:] = 0.95
    elif label == "fist":
        dist[:] = 0.25
        angles[:] = 0.15
    elif label == "peace":
        dist[:] = 0.55
        dist[1] = 0.90  # index tip
        dist[2] = 0.90  # middle tip
        dist[3] = 0.30  # ring tip
        dist[4] = 0.25  # pinky tip
        angles[3:9] = 0.20
        angles[0:6] = 0.90
    elif label == "thumbs_up":
        dist[:] = 0.30
        dist[0] = 0.95  # thumb tip extended
        angles[:] = 0.20
        angles[0:3] = 0.95
    elif label == "pinch":
        dist[:] = 0.50
        dist[0] = 0.35
        dist[1] = 0.35
        extras[0] = 0.15  # thumb-index proximity proxy
    elif label == "neutral":
        dist[:] = 0.45
        angles[:] = 0.55
        extras[:] = 0.4

    return np.concatenate([dist, angles, extras])


def _face_prototype(label: str) -> np.ndarray:
    """Build a class-conditional mean face feature vector (52 blendshapes + 4 ratios)."""
    blend = np.zeros(BLENDSHAPE_DIM, dtype=np.float64)
    idx = {name: i for i, name in enumerate(BLENDSHAPE_NAMES)}

    # Geometric ratios: EAR_L, EAR_R, MAR, brow_eye_norm
    ratios = np.array([0.28, 0.28, 0.25, 0.35], dtype=np.float64)

    if label == "eyebrow_raise":
        blend[idx["browInnerUp"]] = 0.85
        blend[idx["browOuterUpLeft"]] = 0.70
        blend[idx["browOuterUpRight"]] = 0.70
        ratios[3] = 0.55
    elif label == "left_wink":
        blend[idx["eyeBlinkLeft"]] = 0.90
        blend[idx["eyeBlinkRight"]] = 0.10
        ratios[0] = 0.08
        ratios[1] = 0.28
    elif label == "right_wink":
        blend[idx["eyeBlinkLeft"]] = 0.10
        blend[idx["eyeBlinkRight"]] = 0.90
        ratios[0] = 0.28
        ratios[1] = 0.08
    elif label == "mouth_open":
        blend[idx["jawOpen"]] = 0.80
        ratios[2] = 0.65
    elif label == "neutral":
        blend[idx["_neutral"]] = 0.9
        ratios[:] = [0.28, 0.28, 0.22, 0.32]

    return np.concatenate([blend, ratios])


def generate_stream(
    classes: list[str],
    prototype_fn,
    n_per_class: int,
    feature_dim: int,
    noise_std: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows = []
    for label in classes:
        mean = prototype_fn(label)
        assert mean.shape[0] == feature_dim, f"{label}: expected {feature_dim}, got {mean.shape[0]}"
        samples = mean + rng.normal(0.0, noise_std, size=(n_per_class, feature_dim))
        # Clamp blendshape-like first dims for face to [0, 1]
        if feature_dim == FACE_FEATURE_DIM:
            samples[:, :BLENDSHAPE_DIM] = np.clip(samples[:, :BLENDSHAPE_DIM], 0.0, 1.0)
            samples[:, BLENDSHAPE_DIM:] = np.clip(samples[:, BLENDSHAPE_DIM:], 0.0, 1.5)
        else:
            samples = np.clip(samples, -1.0, 1.5)
        for i in range(n_per_class):
            row = {f"f{j}": float(samples[i, j]) for j in range(feature_dim)}
            row["label"] = label
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-per-class", type=int, default=120)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_project_root() / "data" / "raw",
        help="Directory for hand_features.csv and face_features.csv",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    hand_df = generate_stream(
        HAND_CLASSES, _hand_prototype, args.n_per_class, HAND_FEATURE_DIM, args.noise_std, rng
    )
    face_df = generate_stream(
        FACE_CLASSES, _face_prototype, args.n_per_class, FACE_FEATURE_DIM, args.noise_std, rng
    )

    hand_path = args.out_dir / "hand_features.csv"
    face_path = args.out_dir / "face_features.csv"
    hand_df.to_csv(hand_path, index=False)
    face_df.to_csv(face_path, index=False)

    # Also mirror under data/synthetic for CI clarity
    synth_dir = _project_root() / "data" / "synthetic"
    synth_dir.mkdir(parents=True, exist_ok=True)
    hand_df.to_csv(synth_dir / "hand_features.csv", index=False)
    face_df.to_csv(synth_dir / "face_features.csv", index=False)

    print(f"[ok] wrote {hand_path} ({len(hand_df)} rows)")
    print(f"[ok] wrote {face_path} ({len(face_df)} rows)")
    print(f"[ok] mirrored copies under {synth_dir}")


if __name__ == "__main__":
    main()
