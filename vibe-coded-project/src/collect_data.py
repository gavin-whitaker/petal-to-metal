#!/usr/bin/env python3
"""Interactive OpenCV webcam recorder for labeled hand/face feature CSVs."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import pandas as pd

from src.perception.features import face_feature_names, hand_feature_names
from src.perception.tracker import MultimodalTracker
from src.utils import load_config, project_root, resolve_path


def _append_row(csv_path: Path, feature_names: list[str], features, label: str) -> None:
    row = {name: float(val) for name, val in zip(feature_names, features)}
    row["label"] = label
    df = pd.DataFrame([row])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = not csv_path.exists()
    df.to_csv(csv_path, mode="a", header=header, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--stream", choices=["hand", "face", "both"], default="both")
    args = parser.parse_args()

    config = load_config(args.config)
    camera = args.camera if args.camera is not None else int(config.get("camera_index", 0))
    hand_classes = config["hand_classes"]
    face_classes = config["face_classes"]
    hand_csv = resolve_path(config["data_collection"]["hand_csv"])
    face_csv = resolve_path(config["data_collection"]["face_csv"])

    print("Controls:")
    print("  1-6 : select hand class   ", list(enumerate(hand_classes, start=1)))
    print("  q/w/e/r/t : select face class ", list(zip("qwert", face_classes)))
    print("  SPACE : capture sample for current selection(s)")
    print("  ESC / x : quit")

    hand_idx = 0
    face_idx = 0
    hand_counts = {c: 0 for c in hand_classes}
    face_counts = {c: 0 for c in face_classes}

    # Count existing rows if CSVs present
    if hand_csv.exists():
        existing = pd.read_csv(hand_csv)
        for c, n in existing["label"].value_counts().items():
            if c in hand_counts:
                hand_counts[c] = int(n)
    if face_csv.exists():
        existing = pd.read_csv(face_csv)
        for c, n in existing["label"].value_counts().items():
            if c in face_counts:
                face_counts[c] = int(n)

    from src.perception.camera import open_camera

    try:
        cap = open_camera(camera)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)

    with MultimodalTracker(
        hand_model_path=config["paths"]["hand_landmarker"],
        face_model_path=config["paths"]["face_landmarker"],
    ) as tracker:
        ts0 = time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            timestamp_ms = int((time.time() - ts0) * 1000)
            perc = tracker.process(frame, timestamp_ms=timestamp_ms)

            hand_label = hand_classes[hand_idx]
            face_label = face_classes[face_idx]

            # HUD
            y = 24
            cv2.putText(
                frame,
                f"Hand[{hand_idx+1}]: {hand_label} ({hand_counts[hand_label]})  "
                f"present={perc.hand_present}",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0) if perc.hand_present else (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
            y += 22
            cv2.putText(
                frame,
                f"Face[{face_label}]: {face_counts[face_label]}  present={perc.face_present}",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0) if perc.face_present else (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
            y += 22
            cv2.putText(
                frame,
                "SPACE=capture  ESC=quit",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            if perc.hand_landmarks is not None:
                h, w = frame.shape[:2]
                for x, yy, _z in perc.hand_landmarks:
                    cv2.circle(frame, (int(x * w), int(yy * h)), 3, (0, 255, 255), -1)

            cv2.imshow("collect_data", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("x")):
                break
            if ord("1") <= key <= ord("6"):
                hand_idx = min(key - ord("1"), len(hand_classes) - 1)
            face_keys = {ord("q"): 0, ord("w"): 1, ord("e"): 2, ord("r"): 3, ord("t"): 4}
            if key in face_keys:
                face_idx = face_keys[key]
            if key == ord(" "):
                captured = False
                if args.stream in ("hand", "both") and perc.hand_features is not None:
                    _append_row(hand_csv, hand_feature_names(), perc.hand_features, hand_label)
                    hand_counts[hand_label] += 1
                    captured = True
                    print(f"[hand] {hand_label} -> {hand_counts[hand_label]}")
                if args.stream in ("face", "both") and perc.face_features is not None:
                    _append_row(face_csv, face_feature_names(), perc.face_features, face_label)
                    face_counts[face_label] += 1
                    captured = True
                    print(f"[face] {face_label} -> {face_counts[face_label]}")
                if not captured:
                    print("[warn] nothing captured (landmarks missing)")

    cap.release()
    cv2.destroyAllWindows()
    print(f"Hand CSV: {hand_csv}")
    print(f"Face CSV: {face_csv}")


if __name__ == "__main__":
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    main()
