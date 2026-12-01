#!/usr/bin/env python3
"""Real-time multimodal desktop assistant with OpenCV HUD overlay."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src.engine.executor import ActionExecutor
from src.engine.fusion import FusionEngine
from src.models.inference import load_face_predictor, load_hand_predictor
from src.perception.tracker import MultimodalTracker
from src.utils import load_config, project_root, resolve_path


def _draw_confidence_bar(frame, x, y, w, h, value: float, label: str, color) -> None:
    value = float(np.clip(value, 0.0, 1.0))
    cv2.rectangle(frame, (x, y), (x + w, y + h), (40, 40, 40), -1)
    cv2.rectangle(frame, (x, y), (x + int(w * value), y + h), color, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (200, 200, 200), 1)
    cv2.putText(
        frame,
        f"{label} {value:.2f}",
        (x, y - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--baseline", action="store_true", help="Use heuristic classifiers")
    parser.add_argument("--live", action="store_true", help="Disable dry_run (real key events)")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.live:
        config.setdefault("executor", {})["dry_run"] = False

    camera = args.camera if args.camera is not None else int(config.get("camera_index", 0))
    hand_path = resolve_path(config["paths"]["hand_model"])
    face_path = resolve_path(config["paths"]["face_model"])

    use_baseline = args.baseline or (not hand_path.exists()) or (not face_path.exists())
    if use_baseline and not args.baseline:
        print("[warn] trained artifacts missing; falling back to heuristic baseline")

    hand_clf = load_hand_predictor(
        None if use_baseline else hand_path,
        use_baseline=use_baseline,
        classes=config["hand_classes"],
    )
    face_clf = load_face_predictor(
        None if use_baseline else face_path,
        use_baseline=use_baseline,
        classes=config["face_classes"],
    )
    fusion = FusionEngine(config)
    executor = ActionExecutor(config)

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print(f"Could not open camera index {camera}", file=sys.stderr)
        sys.exit(1)

    last_macro = "-"
    fps = 0.0
    t_prev = time.time()
    frame_i = 0

    print(f"Mode={config.get('fusion', {}).get('mode')} dry_run={executor.dry_run}")
    print("Press ESC or q to quit. Press d to toggle dry_run.")

    with MultimodalTracker(
        hand_model_path=config["paths"]["hand_landmarker"],
        face_model_path=config["paths"]["face_landmarker"],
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
            if perc.hand_features is not None:
                hand_label, hand_conf, _ = hand_clf.predict(perc.hand_features)
            if perc.face_features is not None:
                face_label, face_conf, _ = face_clf.predict(perc.face_features)

            decision = fusion.update(hand_label, hand_conf, face_label, face_conf, timestamp)
            if decision.triggered:
                last_macro = executor.execute(decision.action)

            # FPS
            frame_i += 1
            now = time.time()
            if now - t_prev >= 0.5:
                fps = frame_i / (now - t_prev)
                frame_i = 0
                t_prev = now

            # Draw landmarks
            h, w = frame.shape[:2]
            if perc.hand_landmarks is not None:
                for x, y, _z in perc.hand_landmarks:
                    cv2.circle(frame, (int(x * w), int(y * h)), 3, (0, 255, 255), -1)

            # HUD
            cv2.rectangle(frame, (0, 0), (w, 110), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"FPS {fps:.1f} | mode={decision.mode} | dry_run={executor.dry_run}",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Hand: {decision.hand_label}",
                (10, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Face: {decision.face_label}",
                (220, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 200, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Macro: {last_macro} | {decision.reason}",
                (10, 74),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (180, 180, 255),
                1,
                cv2.LINE_AA,
            )
            _draw_confidence_bar(frame, 10, 95, 160, 10, decision.hand_confidence, "H", (0, 255, 0))
            _draw_confidence_bar(frame, 200, 95, 160, 10, decision.face_confidence, "F", (0, 200, 255))

            cv2.imshow("Multimodal Desktop Assistant", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("d"):
                executor.set_dry_run(not executor.dry_run)
                print(f"dry_run={executor.dry_run}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    main()
