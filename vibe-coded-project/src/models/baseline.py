"""Rule-based heuristic classifiers (Gesture Assistant hand rules + face blendshapes)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from src.perception.features import (
    BLENDSHAPE_NAMES,
    FACE_FEATURE_DIM,
    HAND_FEATURE_DIM,
    INDEX_TIP,
    MIDDLE_MCP,
    PINKY_MCP,
    PIP_JOINTS,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
    FINGER_TIPS_NO_THUMB,
    landmarks_to_array,
)

# Gesture Assistant thresholds (tuned on HaGRID-like geometry)
THUMB_EXTENDED_RATIO = 1.3
PINCH_TOUCH_RATIO = 0.35
THUMB_DIRECTION_RATIO = 0.25


class HeuristicHandClassifier:
    """
    Palm-axis finger-extension rules ported from Gesture Assistant.

    Operates on aspect-corrected (21, 3) landmarks when available.
    Class mapping for this course project:
      palm→open_palm, like→thumbs_up, ok/pinch→pinch, dislike→neutral.
    """

    def __init__(self, classes: Sequence[str] | None = None) -> None:
        self.classes = list(
            classes
            or ["open_palm", "fist", "peace", "thumbs_up", "pinch", "neutral"]
        )

    @staticmethod
    def _palm_size(p: np.ndarray) -> float:
        return float(np.linalg.norm(p[MIDDLE_MCP, :2] - p[WRIST, :2])) + 1e-8

    @staticmethod
    def finger_states(p: np.ndarray) -> list[bool]:
        axis = p[MIDDLE_MCP, :2] - p[WRIST, :2]
        axis = axis / (np.linalg.norm(axis) + 1e-8)
        return [
            float(np.dot(p[tip, :2] - p[pip, :2], axis)) > 0.0
            for tip, pip in zip(FINGER_TIPS_NO_THUMB, PIP_JOINTS)
        ]

    def thumb_extended(self, p: np.ndarray) -> bool:
        dist = np.linalg.norm(p[THUMB_TIP, :2] - p[PINKY_MCP, :2])
        return dist / self._palm_size(p) > THUMB_EXTENDED_RATIO

    def thumb_direction(self, p: np.ndarray) -> str:
        dy = (p[THUMB_TIP, 1] - p[THUMB_MCP, 1]) / self._palm_size(p)
        if dy < -THUMB_DIRECTION_RATIO:
            return "up"
        if dy > THUMB_DIRECTION_RATIO:
            return "down"
        return "side"

    def predict_one_landmarks(self, landmarks) -> str:
        p = landmarks_to_array(landmarks)
        index, middle, ring, pinky = self.finger_states(p)
        n_extended = sum((index, middle, ring, pinky))
        palm = self._palm_size(p)
        thumb_index_gap = np.linalg.norm(p[THUMB_TIP, :2] - p[INDEX_TIP, :2]) / palm

        # Pinch / OK proximity
        if thumb_index_gap < PINCH_TOUCH_RATIO:
            return "pinch"
        if n_extended == 4:
            return "open_palm"
        if index and middle and not ring and not pinky:
            return "peace"
        if n_extended == 0:
            if self.thumb_extended(p):
                direction = self.thumb_direction(p)
                if direction == "up":
                    return "thumbs_up"
                return "neutral"
            return "fist"
        if n_extended >= 3:
            return "open_palm"
        if n_extended == 2:
            return "peace"
        if n_extended == 1 and index:
            return "peace"
        return "neutral"

    def predict_proba_from_landmarks(self, landmarks_batch) -> np.ndarray:
        rows = []
        for lm in np.atleast_1d(landmarks_batch):
            arr = np.asarray(lm, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(21, 3)
            label = self.predict_one_landmarks(arr)
            row = np.full(len(self.classes), 0.02, dtype=np.float64)
            if label in self.classes:
                row[self.classes.index(label)] = 0.90
            else:
                row[self.classes.index("neutral") if "neutral" in self.classes else 0] = 0.90
            row /= row.sum()
            rows.append(row)
        return np.asarray(rows, dtype=np.float64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Accept either landmark batches (N,21,3)/(N,63) or feature vectors (N,93).

        Feature-vector path is a coarse fallback for CSV evaluation only;
        live inference should pass landmarks via predict_proba_from_landmarks.
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 3 and X.shape[1:] == (21, 3):
            return self.predict_proba_from_landmarks(X)
        if X.ndim == 2 and X.shape[1] == 63:
            return self.predict_proba_from_landmarks(X.reshape(-1, 21, 3))
        if X.ndim == 2 and X.shape[1] == HAND_FEATURE_DIM:
            # First 63 dims are normalized coords — recover approximate pose
            return self.predict_proba_from_landmarks(X[:, :63].reshape(-1, 21, 3))
        # Unknown layout: neutral prior
        X = np.atleast_2d(X)
        probs = np.full((X.shape[0], len(self.classes)), 1.0 / len(self.classes))
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        idx = proba.argmax(axis=1)
        return np.asarray([self.classes[i] for i in idx])


class HeuristicFaceClassifier:
    """Blendshape + geometry face classifier with optional resting-face calibration."""

    def __init__(self, classes: Sequence[str] | None = None) -> None:
        self.classes = list(
            classes or ["neutral", "eyebrow_raise", "left_wink", "right_wink", "mouth_open"]
        )
        self._idx = {n: i for i, n in enumerate(BLENDSHAPE_NAMES)}
        self._calib_samples: list[tuple[float, float]] = []
        self._base_brow: float | None = None
        self._base_brow_eye: float | None = None

    def reset_calibration(self) -> None:
        """Clear resting-face baseline so calibration can re-run."""
        self._calib_samples.clear()
        self._base_brow = None
        self._base_brow_eye = None

    def update_calibration(self, f: np.ndarray, warmup_frames: int = 15) -> bool:
        """Accumulate resting-face brow metrics over initial neutral frames.

        Returns True once calibration is complete.
        """
        if self._base_brow is not None:
            return True
        if f.shape[0] < FACE_FEATURE_DIM:
            return False
        brow = float(
            max(
                f[self._idx["browInnerUp"]],
                f[self._idx["browOuterUpLeft"]],
                f[self._idx["browOuterUpRight"]],
            )
        )
        brow_eye = float(f[55])
        self._calib_samples.append((brow, brow_eye))
        if len(self._calib_samples) >= warmup_frames:
            arr = np.asarray(self._calib_samples, dtype=np.float64)
            self._base_brow = float(np.median(arr[:, 0]))
            self._base_brow_eye = float(np.median(arr[:, 1]))
            return True
        return False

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
        brow_inner = float(f[self._idx["browInnerUp"]])
        brow_outer_l = float(f[self._idx["browOuterUpLeft"]])
        brow_outer_r = float(f[self._idx["browOuterUpRight"]])
        brow = max(brow_inner, brow_outer_l, brow_outer_r)
        brow_mean = (brow_inner + brow_outer_l + brow_outer_r) / 3.0
        jaw = float(f[self._idx["jawOpen"]])
        ear_l, ear_r, mar, brow_eye = (float(x) for x in f[52:56])

        # Use resting-face delta when calibrated, otherwise use lower smooth thresholds
        if self._base_brow is not None and self._base_brow_eye is not None:
            brow_delta = max(0.0, brow - self._base_brow)
            brow_eye_delta = max(0.0, brow_eye - self._base_brow_eye)
            brow_active = brow_delta > 0.14 or (brow_delta > 0.08 and brow_eye_delta > 0.03)
            eyebrow_score = (
                float(brow_active) * (0.45 + brow_delta + 0.5 * brow_mean)
                + float(brow_eye_delta > 0.035) * 0.35
            )
        else:
            brow_active = brow > 0.22 or (brow > 0.15 and brow_eye > 0.42)
            eyebrow_score = (
                float(brow_active) * (0.45 + brow + 0.3 * brow_mean)
                + float(brow_eye > 0.42) * 0.35
            )

        scores = {
            "mouth_open": float(jaw > 0.35) * (0.6 + jaw) + float(mar > 0.40) * 0.4,
            "left_wink": float(blink_l > 0.50 and blink_r < 0.40) * (0.5 + blink_l)
            + float(ear_l < 0.15 and ear_r > 0.2) * 0.3,
            "right_wink": float(blink_r > 0.50 and blink_l < 0.40) * (0.5 + blink_r)
            + float(ear_r < 0.15 and ear_l > 0.2) * 0.3,
            "eyebrow_raise": eyebrow_score,
            "neutral": 0.25,
        }
        if max(v for k, v in scores.items() if k != "neutral") < 0.35:
            scores["neutral"] = 0.8
        return scores
