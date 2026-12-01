#!/usr/bin/env python3
"""Generate synthetic hand/face feature CSVs for headless testing (93-D hand / 56-D face)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.perception.features import (  # noqa: E402
    BLENDSHAPE_NAMES,
    FACE_FEATURE_DIM,
    HAND_FEATURE_DIM,
    extract_hand_features,
)

HAND_CLASSES = ["open_palm", "fist", "peace", "thumbs_up", "pinch", "neutral"]
FACE_CLASSES = ["neutral", "eyebrow_raise", "left_wink", "right_wink", "mouth_open"]
BLENDSHAPE_DIM = 52


def _project_root() -> Path:
    return _ROOT


def _hand_landmarks_for(label: str, rng: np.random.Generator) -> np.ndarray:
    """Build a plausible aspect-corrected (21,3) landmark cloud per class."""
    pts = np.zeros((21, 3), dtype=np.float64)
    # Base open hand in pixel-ish coords
    pts[0] = [200.0, 300.0, 0.0]  # wrist
    tips_y = {
        "open_palm": 80.0,
        "fist": 250.0,
        "peace": None,
        "thumbs_up": None,
        "pinch": None,
        "neutral": 180.0,
    }
    # MCPs
    for i, x in zip([5, 9, 13, 17], [160, 200, 240, 280]):
        pts[i] = [x, 220.0, 0.0]
    # default fingers curled-ish
    for tip, pip, mcp in [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]:
        pts[pip] = pts[mcp] + np.array([0.0, -20.0, 0.0])
        pts[tip] = pts[mcp] + np.array([0.0, -40.0, 0.0])
    pts[2] = [140.0, 240.0, 0.0]
    pts[4] = [120.0, 200.0, 0.0]

    if label == "open_palm":
        for tip, pip, mcp in [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]:
            pts[pip] = pts[mcp] + np.array([0.0, -60.0, 0.0])
            pts[tip] = pts[mcp] + np.array([0.0, -140.0, 0.0])
        pts[4] = [100.0, 160.0, 0.0]
    elif label == "fist":
        for tip, pip, mcp in [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]:
            pts[pip] = pts[mcp] + np.array([0.0, 10.0, 0.0])
            pts[tip] = pts[mcp] + np.array([0.0, 25.0, 0.0])
        pts[4] = [160.0, 260.0, 0.0]
    elif label == "peace":
        pts[6] = pts[5] + np.array([0.0, -60.0, 0.0])
        pts[8] = pts[5] + np.array([0.0, -140.0, 0.0])
        pts[10] = pts[9] + np.array([0.0, -60.0, 0.0])
        pts[12] = pts[9] + np.array([0.0, -140.0, 0.0])
        pts[14] = pts[13] + np.array([0.0, 10.0, 0.0])
        pts[16] = pts[13] + np.array([0.0, 25.0, 0.0])
        pts[18] = pts[17] + np.array([0.0, 10.0, 0.0])
        pts[20] = pts[17] + np.array([0.0, 25.0, 0.0])
    elif label == "thumbs_up":
        for tip, pip, mcp in [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]:
            pts[pip] = pts[mcp] + np.array([0.0, 10.0, 0.0])
            pts[tip] = pts[mcp] + np.array([0.0, 25.0, 0.0])
        pts[2] = [150.0, 200.0, 0.0]
        pts[4] = [150.0, 120.0, 0.0]  # tip above MCP (image y smaller = up)
    elif label == "pinch":
        pts[4] = [180.0, 180.0, 0.0]
        pts[8] = [185.0, 185.0, 0.0]
        for tip, pip, mcp in [(12, 10, 9), (16, 14, 13), (20, 18, 17)]:
            pts[pip] = pts[mcp] + np.array([0.0, -50.0, 0.0])
            pts[tip] = pts[mcp] + np.array([0.0, -120.0, 0.0])
    else:  # neutral
        for tip, pip, mcp in [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]:
            pts[pip] = pts[mcp] + np.array([0.0, -30.0, 0.0])
            pts[tip] = pts[mcp] + np.array([0.0, -70.0, 0.0])

    pts += rng.normal(0.0, 3.0, size=pts.shape)
    return pts


def _face_prototype(label: str) -> np.ndarray:
    blend = np.zeros(BLENDSHAPE_DIM, dtype=np.float64)
    idx = {name: i for i, name in enumerate(BLENDSHAPE_NAMES)}
    ratios = np.array([0.28, 0.28, 0.25, 0.35], dtype=np.float64)
    if label == "eyebrow_raise":
        blend[idx["browInnerUp"]] = 0.85
        blend[idx["browOuterUpLeft"]] = 0.70
        blend[idx["browOuterUpRight"]] = 0.70
        ratios[3] = 0.55
    elif label == "left_wink":
        blend[idx["eyeBlinkLeft"]] = 0.90
        ratios[0] = 0.08
    elif label == "right_wink":
        blend[idx["eyeBlinkRight"]] = 0.90
        ratios[1] = 0.08
    elif label == "mouth_open":
        blend[idx["jawOpen"]] = 0.80
        ratios[2] = 0.65
    else:
        blend[idx["_neutral"]] = 0.9
    return np.concatenate([blend, ratios])


def main() -> None:
    root = _project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-per-class", type=int, default=120)
    parser.add_argument("--noise-std", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=root / "data" / "raw")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    hand_rows = []
    for label in HAND_CLASSES:
        for _ in range(args.n_per_class):
            pts = _hand_landmarks_for(label, rng)
            feats = extract_hand_features(pts)

            row = {f"f{j}": float(feats[j]) for j in range(HAND_FEATURE_DIM)}
            row["label"] = label
            hand_rows.append(row)
    hand_df = pd.DataFrame(hand_rows)

    face_rows = []
    for label in FACE_CLASSES:
        mean = _face_prototype(label)
        samples = mean + rng.normal(0.0, args.noise_std, size=(args.n_per_class, FACE_FEATURE_DIM))
        samples[:, :BLENDSHAPE_DIM] = np.clip(samples[:, :BLENDSHAPE_DIM], 0.0, 1.0)
        for i in range(args.n_per_class):
            row = {f"f{j}": float(samples[i, j]) for j in range(FACE_FEATURE_DIM)}
            row["label"] = label
            face_rows.append(row)
    face_df = pd.DataFrame(face_rows)

    hand_path = args.out_dir / "hand_features.csv"
    face_path = args.out_dir / "face_features.csv"
    hand_df.to_csv(hand_path, index=False)
    face_df.to_csv(face_path, index=False)

    synth_dir = root / "data" / "synthetic"
    synth_dir.mkdir(parents=True, exist_ok=True)
    hand_df.to_csv(synth_dir / "hand_features.csv", index=False)
    face_df.to_csv(synth_dir / "face_features.csv", index=False)

    print(f"[ok] wrote {hand_path} ({len(hand_df)} rows, dim={HAND_FEATURE_DIM})")
    print(f"[ok] wrote {face_path} ({len(face_df)} rows, dim={FACE_FEATURE_DIM})")


if __name__ == "__main__":
    main()
