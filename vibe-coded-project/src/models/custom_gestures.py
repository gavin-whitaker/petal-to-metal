"""Custom hand gesture recording, storage, mirror augmentation, and MLP retraining."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.models.train import GestureMLP
from src.perception.features import HAND_FEATURE_DIM, extract_hand_features
from src.profile import user_models_dir, user_samples_dir
from src.utils import resolve_path


def user_hand_artifact_path() -> Path:
    return user_models_dir() / "hand_user.joblib"


class SampleStore:
    """Persist raw (N, 21, 3) landmark samples per gesture in per-user app support."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or user_samples_dir()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path_for(self, gesture: str) -> Path:
        safe = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in gesture.strip())
        return self.root / f"{safe}.npz"

    def list_gestures(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for p in sorted(self.root.glob("*.npz")):
            try:
                with np.load(p) as data:
                    arr = data["landmarks"]
                    counts[p.stem] = int(arr.shape[0])
            except Exception:
                continue
        return counts

    def load(self, gesture: str) -> np.ndarray | None:
        p = self._path_for(gesture)
        if not p.exists():
            return None
        with np.load(p) as data:
            return np.asarray(data["landmarks"], dtype=np.float64)

    def add_samples(self, gesture: str, landmarks: np.ndarray) -> int:
        arr = np.asarray(landmarks, dtype=np.float64).reshape(-1, 21, 3)
        existing = self.load(gesture)
        combined = np.concatenate([existing, arr], axis=0) if existing is not None else arr
        p = self._path_for(gesture)
        np.savez_compressed(p, landmarks=combined)
        return int(combined.shape[0])

    def delete(self, gesture: str) -> bool:
        p = self._path_for(gesture)
        if p.exists():
            p.unlink()
            return True
        return False


@dataclass
class SampleRecorder:
    """Accumulates (21, 3) hand landmarks over webcam frames."""

    gesture: str
    target_count: int = 200
    frames: list[np.ndarray] = field(default_factory=list)

    @property
    def done(self) -> bool:
        return len(self.frames) >= self.target_count

    def add(self, landmarks: np.ndarray | None) -> bool:
        if landmarks is None or self.done:
            return False
        arr = np.asarray(landmarks, dtype=np.float64).reshape(21, 3)
        self.frames.append(arr.copy())
        return True

    def to_array(self) -> np.ndarray:
        if not self.frames:
            return np.zeros((0, 21, 3), dtype=np.float64)
        return np.stack(self.frames, axis=0)


def _mirror_landmarks(pts: np.ndarray) -> np.ndarray:
    mirrored = pts.copy()
    mirrored[:, 0] = -mirrored[:, 0]
    return mirrored


def _load_base_hand_features() -> tuple[np.ndarray, np.ndarray]:
    for rel in ("data/raw/hand_features.csv", "data/synthetic/hand_features.csv"):
        p = resolve_path(rel)
        if p.exists():
            df = pd.read_csv(p)
            if "label" in df.columns:
                cols = [c for c in df.columns if c != "label"]
                return (
                    df[cols].to_numpy(dtype=np.float64),
                    df["label"].astype(str).to_numpy(),
                )
    return np.zeros((0, HAND_FEATURE_DIM), dtype=np.float64), np.asarray([], dtype=str)


def retrain_custom_hand_model(
    store: SampleStore,
    out_dir: Path | None = None,
    epochs: int = 35,
    progress_cb: Callable[[int, str], None] | None = None,
) -> tuple[Path, float, list[str]]:
    """Combine base hand features + user samples (with mirroring) and train GestureMLP."""
    if progress_cb:
        progress_cb(5, "Loading base features and custom samples...")

    X_base, y_base = _load_base_hand_features()
    X_parts = [X_base] if len(X_base) > 0 else []
    y_parts = [y_base] if len(y_base) > 0 else []

    for gesture, _count in store.list_gestures().items():
        pts_arr = store.load(gesture)
        if pts_arr is None or len(pts_arr) == 0:
            continue
        feats = []
        for pts in pts_arr:
            feats.append(extract_hand_features(pts))
            feats.append(extract_hand_features(_mirror_landmarks(pts)))
        X_parts.append(np.asarray(feats, dtype=np.float64))
        y_parts.append(np.asarray([gesture] * len(feats), dtype=str))

    if not X_parts:
        raise ValueError("No training samples available (neither base CSV nor custom samples).")

    X = np.concatenate(X_parts, axis=0)
    y_raw = np.concatenate(y_parts, axis=0)

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)
    classes = [str(c) for c in encoder.classes_]

    if len(classes) < 2:
        raise ValueError("Need at least 2 gesture classes to train a classifier.")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    model = GestureMLP(in_dim=X.shape[1], n_classes=len(classes), hidden=128, dropout=0.2)
    ds = TensorDataset(
        torch.tensor(X_train_s, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    loader = DataLoader(ds, batch_size=32, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for ep in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        if progress_cb:
            pct = 15 + int(75 * (ep + 1) / epochs)
            progress_cb(pct, f"Training MLP epoch {ep + 1}/{epochs}...")

    model.eval()
    with torch.no_grad():
        val_pred = model(torch.tensor(X_val_s, dtype=torch.float32)).argmax(dim=1).numpy()
    acc = float(accuracy_score(y_val, val_pred))

    target_dir = out_dir or user_models_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    mlp_path = target_dir / "hand_user_mlp.pt"
    artifact_path = target_dir / "hand_user.joblib"

    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_dim": X.shape[1],
            "n_classes": len(classes),
            "hidden": 128,
            "dropout": 0.2,
            "classes": classes,
        },
        mlp_path,
    )
    joblib.dump(
        {
            "model_type": "mlp",
            "scaler": scaler,
            "label_encoder": encoder,
            "classes": classes,
            "mlp_path": str(mlp_path),
            "val_accuracy": acc,
        },
        artifact_path,
    )
    if progress_cb:
        progress_cb(100, f"Done (val accuracy {acc:.1%})")
    return artifact_path, acc, classes
