#!/usr/bin/env python3
"""Download official MediaPipe Tasks .task model assets into models/pretrained/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from urllib.request import urlretrieve

HAND_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
FACE_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

MODELS = {
    "hand_landmarker.task": HAND_URL,
    "face_landmarker.task": FACE_URL,
}


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def download_models(dest_dir: Path, force: bool = False) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in MODELS.items():
        target = dest_dir / filename
        if target.exists() and not force:
            print(f"[skip] {target} already exists (use --force to re-download)")
            continue
        print(f"[download] {filename}")
        print(f"           {url}")
        tmp = target.with_suffix(".tmp")
        try:
            urlretrieve(url, tmp)
            tmp.replace(target)
            print(f"[ok] saved {target} ({target.stat().st_size:,} bytes)")
        except Exception as exc:  # noqa: BLE001
            if tmp.exists():
                tmp.unlink()
            print(f"[error] failed to download {filename}: {exc}", file=sys.stderr)
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=_project_root() / "models" / "pretrained",
        help="Destination directory for .task files",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if files already exist",
    )
    args = parser.parse_args()
    download_models(args.dest, force=args.force)
    print("Done. MediaPipe model assets are ready.")


if __name__ == "__main__":
    main()
