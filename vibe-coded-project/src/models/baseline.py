"""Rule-based heuristic classifiers for hand poses and facial triggers."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from src.perception.features import BLENDSHAPE_NAMES, FACE_FEATURE_DIM, HAND_FEATURE_DIM


class HeuristicHandClassifier:
    """
    Non-ML hand pose classifier using fingertip distance / curl proxies.

    Feature layout from extract_hand_features:
      f0..f4   fingertip→wrist distances (thumb, index, middle, ring, pinky)
      f5..f8   adjacent fingertip distances
      f9..f14  structural distances (f10 is thumb-index proximity)
      f15..f29 joint angle cosines
      f30      thumb-index Euclidean (pinch proximity)
      f31..f35 summaries
    """

    def __init__(self, classes: Sequence[str] | None = None) -> None:
        self.classes = list(
            classes
            or ["open_palm", "fist", "peace", "thumbs_up", "pinch", "neutral"]
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        probs = np.zeros((X.shape[0], len(self.classes)), dtype=np.float64)
        for i, row in enumerate(X):
            scores = self._score_row(row)
            # soft-max over heuristic scores
            arr = np.asarray([scores.get(c, 0.05) for c in self.classes], dtype=np.float64)
            arr = np.clip(arr, 1e-6, None)
            probs[i] = arr / arr.sum()
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        idx = proba.argmax(axis=1)
        return np.asarray([self.classes[i] for i in idx])

    def _score_row(self, f: np.ndarray) -> dict[str, float]:
        if f.shape[0] < HAND_FEATURE_DIM:
            raise ValueError(f"Expected {HAND_FEATURE_DIM} hand features, got {f.shape[0]}")
        tip = f[0:5]
        pinch = float(f[30])
        mean_tip = float(np.mean(tip))
        thumb, index, middle, ring, pinky = tip

        scores = {
            "open_palm": float(mean_tip > 0.7) * (0.5 + mean_tip),
            "fist": float(mean_tip < 0.4) * (0.5 + (0.4 - mean_tip)),
            "peace": float(index > 0.7 and middle > 0.7 and ring < 0.45 and pinky < 0.45)
            * (0.6 + 0.5 * (index + middle) / 2),
            "thumbs_up": float(thumb > 0.7 and np.mean(tip[1:]) < 0.45)
            * (0.6 + 0.5 * thumb),
            "pinch": float(pinch < 0.35 and index < 0.6 and thumb < 0.6)
            * (0.6 + (0.35 - pinch)),
            "neutral": 0.25,
        }
        # boost neutral when nothing else is strong
        if max(v for k, v in scores.items() if k != "neutral") < 0.45:
            scores["neutral"] = 0.7
        return scores


class HeuristicFaceClassifier:
    """
    Non-ML face gesture classifier from blendshape thresholds + ratios.

    Feature layout: 52 blendshapes (BLENDSHAPE_NAMES) + EAR_L, EAR_R, MAR, brow_eye.
    """

    def __init__(self, classes: Sequence[str] | None = None) -> None:
        self.classes = list(
            classes or ["neutral", "eyebrow_raise", "left_wink", "right_wink", "mouth_open"]
        )
        self._idx = {n: i for i, n in enumerate(BLENDSHAPE_NAMES)}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        probs = np.zeros((X.shape[0], len(self.classes)), dtype=np.float64)
        for i, row in enumerate(X):
            scores = self._score_row(row)
            arr = np.asarray([scores.get(c, 0.05) for c in self.classes], dtype=np.float64)
            arr = np.clip(arr, 1e-6, None)
            probs[i] = arr / arr.sum()
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        idx = proba.argmax(axis=1)
        return np.asarray([self.classes[i] for i in idx])

    def _score_row(self, f: np.ndarray) -> dict[str, float]:
        if f.shape[0] < FACE_FEATURE_DIM:
            raise ValueError(f"Expected {FACE_FEATURE_DIM} face features, got {f.shape[0]}")
        blink_l = float(f[self._idx["eyeBlinkLeft"]])
        blink_r = float(f[self._idx["eyeBlinkRight"]])
        brow = float(
            max(
                f[self._idx["browInnerUp"]],
                f[self._idx["browOuterUpLeft"]],
                f[self._idx["browOuterUpRight"]],
            )
        )
        jaw = float(f[self._idx["jawOpen"]])
        ear_l, ear_r, mar, brow_eye = f[52:56]

        scores = {
            "left_wink": float(blink_l > 0.55 and blink_r < 0.35) * (0.5 + blink_l)
            + float(ear_l < 0.15 and ear_r > 0.2) * 0.3,
            "right_wink": float(blink_r > 0.55 and blink_l < 0.35) * (0.5 + blink_r)
            + float(ear_r < 0.15 and ear_l > 0.2) * 0.3,
            "eyebrow_raise": float(brow > 0.45) * (0.5 + brow) + float(brow_eye > 0.45) * 0.2,
            "mouth_open": float(jaw > 0.45) * (0.5 + jaw) + float(mar > 0.45) * 0.25,
            "neutral": 0.3,
        }
        if max(v for k, v in scores.items() if k != "neutral") < 0.4:
            scores["neutral"] = 0.75
        return scores
