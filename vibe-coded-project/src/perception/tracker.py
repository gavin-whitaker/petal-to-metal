"""MediaPipe Tasks API wrappers for HandLandmarker and FaceLandmarker."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.perception.features import (
    extract_face_features,
    extract_hand_features,
    landmarks_to_array,
)
from src.utils import project_root, resolve_path


@dataclass
class FramePerception:
    """Per-frame perception outputs used by collection / inference / HUD."""

    hand_landmarks: np.ndarray | None = None  # aspect-corrected (21,3)
    hand_landmarks_norm: np.ndarray | None = None  # normalized [0,1] for drawing
    hand_features: np.ndarray | None = None
    face_landmarks: np.ndarray | None = None
    face_landmarks_norm: np.ndarray | None = None
    face_blendshapes: list[Any] | None = None
    face_features: np.ndarray | None = None
    hand_present: bool = False
    face_present: bool = False
    handedness: str = "any"


class MultimodalTracker:
    """
    VIDEO-mode tracker using mediapipe.tasks.vision.

    Hands use Gesture Assistant confidence defaults + aspect-corrected features.
    Face uses FaceLandmarker with blendshapes for expression classes.
    """

    def __init__(
        self,
        hand_model_path: str | Path | None = None,
        face_model_path: str | Path | None = None,
        num_hands: int = 1,
        min_hand_detection_confidence: float = 0.7,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
        detect_max_dim: int | None = 640,
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._vision = vision
        self._BaseOptions = mp_python.BaseOptions
        self._RunningMode = vision.RunningMode

        hand_path = resolve_path(
            hand_model_path or "models/pretrained/hand_landmarker.task"
        )
        face_path = resolve_path(
            face_model_path or "models/pretrained/face_landmarker.task"
        )
        self._ensure_models(hand_path, face_path)

        hand_options = vision.HandLandmarkerOptions(
            base_options=self._BaseOptions(model_asset_path=str(hand_path)),
            running_mode=self._RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_hand_detection_confidence,
            min_hand_presence_confidence=min_hand_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        face_options = vision.FaceLandmarkerOptions(
            base_options=self._BaseOptions(model_asset_path=str(face_path)),
            running_mode=self._RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=min_face_detection_confidence,
            min_face_presence_confidence=min_face_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        self._hand = vision.HandLandmarker.create_from_options(hand_options)
        self._face = vision.FaceLandmarker.create_from_options(face_options)
        self._frame_ts_ms = 0
        self._detect_max_dim = detect_max_dim

    @staticmethod
    def _ensure_models(hand_path: Path, face_path: Path) -> None:
        missing = [p for p in (hand_path, face_path) if not p.exists()]
        if not missing:
            return
        import importlib.util

        script = project_root() / "scripts" / "download_models.py"
        spec = importlib.util.spec_from_file_location("download_models", script)
        if spec is None or spec.loader is None:
            raise FileNotFoundError(f"Cannot load {script}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.download_models(project_root() / "models" / "pretrained")
        still_missing = [p for p in (hand_path, face_path) if not p.exists()]
        if still_missing:
            names = ", ".join(str(p) for p in still_missing)
            raise FileNotFoundError(
                f"Missing MediaPipe model assets: {names}. "
                "Run: python scripts/download_models.py"
            )

    def _to_mp_image(self, frame_bgr: np.ndarray):
        if self._detect_max_dim is not None:
            h, w = frame_bgr.shape[:2]
            longest = max(h, w)
            if longest > self._detect_max_dim:
                scale = self._detect_max_dim / float(longest)
                frame_bgr = cv2.resize(
                    frame_bgr,
                    (max(1, int(w * scale)), max(1, int(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

    @staticmethod
    def _norm_landmarks(landmark_list) -> np.ndarray:
        return np.asarray([[lm.x, lm.y, lm.z] for lm in landmark_list], dtype=np.float64)

    def process(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: int | None = None,
        run_face: bool = True,
    ) -> FramePerception:
        if timestamp_ms is None:
            self._frame_ts_ms += 33
            timestamp_ms = self._frame_ts_ms
        else:
            # MediaPipe VIDEO mode requires strictly increasing timestamps
            if timestamp_ms <= self._frame_ts_ms:
                timestamp_ms = self._frame_ts_ms + 1
            self._frame_ts_ms = timestamp_ms

        h, w = frame_bgr.shape[:2]
        image_size = (w, h)
        mp_image = self._to_mp_image(frame_bgr)
        hand_result = self._hand.detect_for_video(mp_image, timestamp_ms)
        face_result = self._face.detect_for_video(mp_image, timestamp_ms) if run_face else None

        out = FramePerception()

        if hand_result.hand_landmarks:
            norm = self._norm_landmarks(hand_result.hand_landmarks[0])
            out.hand_landmarks_norm = norm
            out.hand_landmarks = landmarks_to_array(norm, image_size=image_size)
            out.hand_features = extract_hand_features(out.hand_landmarks)
            out.hand_present = True
            if hand_result.handedness and hand_result.handedness[0]:
                cat = getattr(hand_result.handedness[0][0], "category_name", "") or ""
                # Feed is mirrored in live view, so MediaPipe "Left" corresponds to user's right hand
                low = cat.lower()
                if low == "left":
                    out.handedness = "right"
                elif low == "right":
                    out.handedness = "left"

        if face_result is not None and face_result.face_landmarks:
            norm = self._norm_landmarks(face_result.face_landmarks[0])
            out.face_landmarks_norm = norm
            out.face_landmarks = norm
            out.face_present = True
            blend = None
            if face_result.face_blendshapes:
                blend = face_result.face_blendshapes[0]
            out.face_blendshapes = list(blend) if blend is not None else None
            out.face_features = extract_face_features(blend, norm, image_size=image_size)

        return out

    def close(self) -> None:
        self._hand.close()
        self._face.close()

    def __enter__(self) -> "MultimodalTracker":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
