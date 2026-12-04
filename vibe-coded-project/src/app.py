#!/usr/bin/env python3
"""Real-time multimodal desktop assistant (Gesture Assistant-style hand tracking + face HUD)."""

from __future__ import annotations

import argparse
from collections import Counter, deque
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src.engine.executor import ActionExecutor
from src.engine.fusion import FusionEngine
from src.models.baseline import HeuristicHandClassifier
from src.models.inference import load_face_predictor, load_hand_predictor
from src.perception.camera import open_camera
from src.perception.features import LEFT_BROW_LANDMARKS, RIGHT_BROW_LANDMARKS
from src.perception.tracker import MultimodalTracker
from src.utils import load_config, project_root, resolve_path

# MediaPipe hand skeleton connections (same topology as Solutions Hands)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def _draw_text(frame, text: str, org, color=(255, 255, 255), scale: float = 0.6, thickness: int = 2) -> None:
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _draw_hand_skeleton(frame, landmarks_norm: np.ndarray) -> None:
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _z in landmarks_norm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (80, 220, 80), 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 3, (0, 255, 255), -1, cv2.LINE_AA)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    pad = 20
    cv2.rectangle(
        frame,
        (max(0, min(xs) - pad), max(0, min(ys) - pad)),
        (min(w, max(xs) + pad), min(h, max(ys) + pad)),
        (80, 220, 80),
        2,
    )


def _draw_face_mesh_sparse(frame, landmarks_norm: np.ndarray) -> None:
    """Draw a light face outline + eyebrow arches so expression tracking is visible."""
    h, w = frame.shape[:2]
    key = [33, 133, 362, 263, 61, 291, 13, 14, 1, 152]
    for idx in key:
        if idx < len(landmarks_norm):
            x, y = int(landmarks_norm[idx, 0] * w), int(landmarks_norm[idx, 1] * h)
            cv2.circle(frame, (x, y), 2, (0, 200, 255), -1, cv2.LINE_AA)
    for brow_chain in (LEFT_BROW_LANDMARKS, RIGHT_BROW_LANDMARKS):
        pts = [
            (int(landmarks_norm[i, 0] * w), int(landmarks_norm[i, 1] * h))
            for i in brow_chain
            if i < len(landmarks_norm)
        ]
        for a, b in zip(pts, pts[1:]):
            cv2.line(frame, a, b, (255, 220, 0), 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, p, 2, (255, 255, 0), -1, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--baseline", action="store_true", help="Force heuristic classifiers")
    parser.add_argument("--ml", action="store_true", help="Prefer trained ML models when present")
    parser.add_argument("--live", action="store_true", help="Disable dry_run (real key events)")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.live:
        config.setdefault("executor", {})["dry_run"] = False

    camera = args.camera if args.camera is not None else int(config.get("camera_index", 1))
    hand_path = resolve_path(config["paths"]["hand_model"])
    face_path = resolve_path(config["paths"]["face_model"])
    live_cfg = config.get("live", {})
    prefer_hand_baseline = bool(live_cfg.get("prefer_hand_baseline", True))
    prefer_face_baseline = bool(live_cfg.get("prefer_face_baseline", True))
    detect_max_dim = live_cfg.get("detect_max_dim", 640)

    use_hand_baseline = True
    if args.ml and hand_path.exists() and not args.baseline:
        use_hand_baseline = False
    elif args.baseline or prefer_hand_baseline or (not hand_path.exists()):
        use_hand_baseline = True

    use_face_baseline = True
    if args.ml and face_path.exists() and not args.baseline:
        use_face_baseline = False
    elif args.baseline or prefer_face_baseline or (not face_path.exists()):
        use_face_baseline = True

    if use_hand_baseline:
        print("[hand] using Gesture Assistant heuristic classifier")
    else:
        print(f"[hand] using trained model {hand_path}")
    if use_face_baseline:
        print("[face] using calibrated blendshape+geometry heuristic")
    else:
        print(f"[face] using trained model {face_path}")

    hand_clf = load_hand_predictor(
        None if use_hand_baseline else hand_path,
        use_baseline=use_hand_baseline,
        classes=config["hand_classes"],
    )
    face_clf = load_face_predictor(
        None if use_face_baseline else face_path,
        use_baseline=use_face_baseline,
        classes=config["face_classes"],
    )
    hand_heuristic = HeuristicHandClassifier(config["hand_classes"])
    fusion = FusionEngine(config)
    executor = ActionExecutor(config)

    conf = config.get("confidence", {})
    try:
        cap = open_camera(camera, target_fps=int(config.get("target_fps", 30)))
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)

    last_macro = "-"
    fps = 0.0
    prev = time.perf_counter()

    print(f"Mode={config.get('fusion', {}).get('mode')} dry_run={executor.dry_run}")
    print("Press ESC or q to quit. Press d to toggle dry_run, c to recalibrate face.")

    face_window: deque[str] = deque(maxlen=5)
    face_calibrated = not use_face_baseline

    with MultimodalTracker(
        hand_model_path=config["paths"]["hand_landmarker"],
        face_model_path=config["paths"]["face_landmarker"],
        min_hand_detection_confidence=float(conf.get("hand_detection", 0.7)),
        min_hand_presence_confidence=float(conf.get("hand_presence", 0.5)),
        min_tracking_confidence=float(conf.get("hand_tracking", 0.5)),
        min_face_detection_confidence=float(conf.get("face_detection", 0.5)),
        min_face_presence_confidence=float(conf.get("face_presence", 0.5)),
        detect_max_dim=int(detect_max_dim) if detect_max_dim is not None else None,
    ) as tracker:
        t0 = time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            timestamp = time.time() - t0
            perc = tracker.process(frame, timestamp_ms=int(timestamp * 1000))

            hand_label, hand_conf = "neutral", 0.0
            face_label, face_conf = "neutral", 0.0

            if perc.hand_landmarks is not None:
                if use_hand_baseline:
                    hand_label = hand_heuristic.predict_one_landmarks(perc.hand_landmarks)
                    hand_conf = 1.0
                elif perc.hand_features is not None:
                    hand_label, hand_conf, _ = hand_clf.predict(perc.hand_features)

            if perc.face_features is not None:
                if use_face_baseline and not face_calibrated:
                    face_calibrated = face_clf.model.update_calibration(perc.face_features)
                raw_face_label, face_conf, _ = face_clf.predict(perc.face_features)
                face_window.append(raw_face_label)
                face_label = Counter(face_window).most_common(1)[0][0]

            decision = fusion.update(hand_label, hand_conf, face_label, face_conf, timestamp)
            if decision.triggered:
                last_macro = executor.execute(decision.action)

            now = time.perf_counter()
            dt = max(now - prev, 1e-6)
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt
            prev = now

            if perc.hand_landmarks_norm is not None:
                _draw_hand_skeleton(frame, perc.hand_landmarks_norm)
            if perc.face_landmarks_norm is not None:
                _draw_face_mesh_sparse(frame, perc.face_landmarks_norm)

            h, w = frame.shape[:2]
            _draw_text(frame, f"FPS {fps:5.1f}  mode={decision.mode}  dry_run={executor.dry_run}", (10, 28))
            _draw_text(
                frame,
                f"Hand: {decision.hand_label} ({hand_conf:.2f})  stable={decision.stable_hand or '-'}",
                (10, 58),
                (80, 220, 80),
            )
            _draw_text(
                frame,
                f"Face: {decision.face_label} ({face_conf:.2f})",
                (10, 88),
                (0, 200, 255),
            )
            _draw_text(frame, f"Macro: {last_macro} | {decision.reason}", (10, h - 20), (0, 220, 255))

            cv2.imshow("Multimodal Desktop Assistant", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("d"):
                executor.set_dry_run(not executor.dry_run)
                print(f"dry_run={executor.dry_run}")
            if key == ord("c") and use_face_baseline:
                face_clf.model.reset_calibration()
                face_calibrated = False
                face_window.clear()
                print("Face baseline calibration reset.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    main()
