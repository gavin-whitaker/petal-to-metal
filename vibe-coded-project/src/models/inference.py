"""Load trained hand/face classifiers and emit class probabilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from src.models.baseline import HeuristicFaceClassifier, HeuristicHandClassifier
from src.models.train import GestureMLP
from src.utils import resolve_path


class StreamPredictor:
    """Unified predictor for a single modality (hand or face)."""

    def __init__(
        self,
        artifact_path: str | Path | None = None,
        stream: str = "hand",
        use_baseline: bool = False,
        classes: list[str] | None = None,
    ) -> None:
        self.stream = stream
        self.use_baseline = use_baseline
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.model_type = "baseline"
        self.classes: list[str] = list(classes or [])

        if use_baseline or artifact_path is None:
            if stream == "hand":
                self.model = HeuristicHandClassifier(self.classes or None)
            else:
                self.model = HeuristicFaceClassifier(self.classes or None)
            self.classes = list(self.model.classes)
            self.model_type = "baseline"
            return

        path = resolve_path(artifact_path)
        if not path.exists():
            raise FileNotFoundError(f"Missing model artifact: {path}")

        artifact: dict[str, Any] = joblib.load(path)
        self.model_type = artifact["model_type"]
        self.scaler = artifact["scaler"]
        self.label_encoder = artifact["label_encoder"]
        self.classes = list(artifact.get("classes") or self.label_encoder.classes_)

        if self.model_type == "mlp":
            mlp_path = artifact.get("mlp_path")
            if not mlp_path:
                raise ValueError("MLP artifact missing mlp_path")
            ckpt = torch.load(resolve_path(mlp_path), map_location="cpu", weights_only=False)
            mlp = GestureMLP(
                in_dim=int(ckpt["in_dim"]),
                n_classes=int(ckpt["n_classes"]),
                hidden=int(ckpt.get("hidden", 64)),
                dropout=float(ckpt.get("dropout", 0.2)),
            )
            mlp.load_state_dict(ckpt["state_dict"])
            mlp.eval()
            self.model = mlp
        else:
            self.model = artifact["model"]
            # Avoid per-frame joblib/OpenMP thread-pool overhead on single-sample inference
            if hasattr(self.model, "n_jobs"):
                self.model.n_jobs = 1

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(features, dtype=np.float64))
        if self.model_type == "baseline":
            return self.model.predict_proba(X)

        Xs = self.scaler.transform(X) if self.scaler is not None else X
        if self.model_type == "mlp":
            with torch.no_grad():
                logits = self.model(torch.tensor(Xs, dtype=torch.float32))
                return torch.softmax(logits, dim=1).numpy()
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(Xs)
        # fallback decision function -> softmax-like
        pred = self.model.predict(Xs)
        proba = np.zeros((Xs.shape[0], len(self.classes)), dtype=np.float64)
        for i, p in enumerate(pred):
            # label encoder may use ints
            if self.label_encoder is not None and np.issubdtype(type(p), np.integer):
                idx = int(p)
            else:
                idx = list(self.classes).index(p)
            proba[i, idx] = 1.0
        return proba

    def predict(self, features: np.ndarray) -> tuple[str, float, np.ndarray]:
        proba = self.predict_proba(features)[0]
        idx = int(np.argmax(proba))
        conf = float(proba[idx])
        if self.label_encoder is not None and self.model_type != "baseline":
            label = str(self.label_encoder.inverse_transform([idx])[0])
        else:
            label = str(self.classes[idx])
        return label, conf, proba


def load_hand_predictor(
    artifact_path: str | Path | None = None,
    use_baseline: bool = False,
    classes: list[str] | None = None,
) -> StreamPredictor:
    return StreamPredictor(
        artifact_path=artifact_path or "models/trained/hand_best.joblib",
        stream="hand",
        use_baseline=use_baseline,
        classes=classes,
    )


def load_face_predictor(
    artifact_path: str | Path | None = None,
    use_baseline: bool = False,
    classes: list[str] | None = None,
) -> StreamPredictor:
    return StreamPredictor(
        artifact_path=artifact_path or "models/trained/face_best.joblib",
        stream="face",
        use_baseline=use_baseline,
        classes=classes,
    )
