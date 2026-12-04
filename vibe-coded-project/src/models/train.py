"""Train and compare RF, RBF-SVM, and PyTorch MLP for hand and face streams."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

from src.utils import load_config, project_root, resolve_path


class GestureMLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_feature_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    if "label" not in df.columns:
        raise ValueError(f"{path} missing 'label' column")
    feature_cols = [c for c in df.columns if c != "label"]
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["label"].astype(str).to_numpy()
    return X, y


def _train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_classes: int,
    cfg: dict[str, Any],
    seed: int,
) -> tuple[GestureMLP, float]:
    device = torch.device("cpu")
    model = GestureMLP(
        in_dim=X_train.shape[1],
        n_classes=n_classes,
        hidden=int(cfg.get("mlp_hidden", 64)),
        dropout=float(cfg.get("mlp_dropout", 0.2)),
    ).to(device)

    ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    loader = DataLoader(ds, batch_size=int(cfg.get("mlp_batch_size", 32)), shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg.get("mlp_lr", 1e-3)))
    loss_fn = nn.CrossEntropyLoss()
    epochs = int(cfg.get("mlp_epochs", 40))

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            logits = model(xb.to(device))
            loss = loss_fn(logits, yb.to(device))
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_val, dtype=torch.float32))
        pred = logits.argmax(dim=1).numpy()
    f1 = f1_score(y_val, pred, average="macro", zero_division=0)
    return model, float(f1)


def _cv_sklearn(model, X: np.ndarray, y: np.ndarray, n_folds: int, seed: int) -> float:
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    scores = []
    for train_idx, val_idx in skf.split(X, y):
        clf = model.__class__(**model.get_params())
        clf.fit(X[train_idx], y[train_idx])
        pred = clf.predict(X[val_idx])
        scores.append(f1_score(y[val_idx], pred, average="macro", zero_division=0))
    return float(np.mean(scores))


def _cv_mlp(
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    cfg: dict[str, Any],
    n_folds: int,
    seed: int,
) -> float:
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    scores = []
    for train_idx, val_idx in skf.split(X, y):
        _, f1 = _train_mlp(
            X[train_idx], y[train_idx], X[val_idx], y[val_idx], n_classes, cfg, seed
        )
        scores.append(f1)
    return float(np.mean(scores))


def train_stream(
    name: str,
    csv_path: Path,
    out_dir: Path,
    classes: list[str],
    cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    print(f"\n=== Training {name} stream from {csv_path} ===")
    X, y_raw = load_feature_csv(csv_path)
    encoder = LabelEncoder()
    # Prefer configured class order, then any unexpected labels
    present = set(y_raw)
    ordered = [c for c in classes if c in present] + sorted(present - set(classes))
    encoder.fit(ordered)
    y = encoder.transform(y_raw)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=float(cfg.get("test_size", 0.2)),
        random_state=seed,
        stratify=y,
    )

    n_folds = int(cfg.get("n_folds", 5))
    results: dict[str, Any] = {"stream": name, "models": {}}

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=None, random_state=seed, n_jobs=-1
    )
    svm = SVC(kernel="rbf", probability=True, random_state=seed)

    candidates: list[tuple[str, Any, float]] = []

    for label, model in [("random_forest", rf), ("svm_rbf", svm)]:
        cv_f1 = _cv_sklearn(model, X_train, y_train, n_folds, seed)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        hold_f1 = float(f1_score(y_test, pred, average="macro", zero_division=0))
        hold_acc = float(accuracy_score(y_test, pred))
        results["models"][label] = {
            "cv_macro_f1": cv_f1,
            "test_macro_f1": hold_f1,
            "test_accuracy": hold_acc,
        }
        print(f"  {label}: cv_f1={cv_f1:.3f} test_f1={hold_f1:.3f} acc={hold_acc:.3f}")
        candidates.append((label, model, hold_f1))

    cv_mlp = _cv_mlp(X_train, y_train, len(encoder.classes_), cfg, n_folds, seed)
    mlp, _ = _train_mlp(
        X_train, y_train, X_test, y_test, len(encoder.classes_), cfg, seed
    )
    mlp.eval()
    with torch.no_grad():
        logits = mlp(torch.tensor(X_test, dtype=torch.float32))
        pred = logits.argmax(dim=1).numpy()
    hold_f1 = float(f1_score(y_test, pred, average="macro", zero_division=0))
    hold_acc = float(accuracy_score(y_test, pred))
    results["models"]["mlp"] = {
        "cv_macro_f1": cv_mlp,
        "test_macro_f1": hold_f1,
        "test_accuracy": hold_acc,
    }
    print(f"  mlp: cv_f1={cv_mlp:.3f} test_f1={hold_f1:.3f} acc={hold_acc:.3f}")
    candidates.append(("mlp", mlp, hold_f1))

    best_name, best_model, best_f1 = max(candidates, key=lambda t: t[2])
    results["best_model"] = best_name
    results["best_test_macro_f1"] = best_f1
    print(f"  -> best: {best_name} (test macro-F1={best_f1:.3f})")

    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / f"{name}_mlp.pt"
    torch.save(
        {
            "state_dict": mlp.state_dict(),
            "in_dim": X.shape[1],
            "n_classes": len(encoder.classes_),
            "hidden": int(cfg.get("mlp_hidden", 64)),
            "dropout": float(cfg.get("mlp_dropout", 0.2)),
        },
        pt_path,
    )

    def _make_artifact(m_type: str, m_obj: Any) -> dict[str, Any]:
        art: dict[str, Any] = {
            "model_type": m_type,
            "model": None if m_type == "mlp" else m_obj,
            "scaler": scaler,
            "label_encoder": encoder,
            "stream": name,
            "feature_dim": int(X.shape[1]),
            "classes": list(encoder.classes_),
        }
        if m_type == "mlp":
            art["mlp_path"] = str(pt_path)
        return art

    short_names = {"random_forest": "rf", "svm_rbf": "svm", "mlp": "mlp"}
    for m_type, m_obj, _score in candidates:
        joblib.dump(_make_artifact(m_type, m_obj), out_dir / f"{name}_{short_names[m_type]}.joblib")

    joblib_path = out_dir / f"{name}_best.joblib"
    joblib.dump(_make_artifact(best_name, best_model), joblib_path)
    results["artifact"] = str(joblib_path)
    if best_name == "mlp":
        results["mlp_weights"] = str(pt_path)

    metrics_path = out_dir / f"{name}_train_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--hand-csv", type=Path, default=None)
    parser.add_argument("--face-csv", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config.get("seed", 42))
    set_seed(seed)
    train_cfg = config.get("training", {})
    out_dir = resolve_path("models/trained")

    hand_csv = resolve_path(args.hand_csv or config["paths"]["hand_data"])
    face_csv = resolve_path(args.face_csv or config["paths"]["face_data"])

    if not hand_csv.exists() or not face_csv.exists():
        raise FileNotFoundError(
            f"Missing CSVs. Expected {hand_csv} and {face_csv}. "
            "Run: python scripts/generate_synthetic_data.py"
        )

    hand_results = train_stream(
        "hand", hand_csv, out_dir, config["hand_classes"], train_cfg, seed
    )
    face_results = train_stream(
        "face", face_csv, out_dir, config["face_classes"], train_cfg, seed
    )

    summary = {"hand": hand_results, "face": face_results}
    summary_path = out_dir / "train_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[ok] wrote {summary_path}")


if __name__ == "__main__":
    # Allow `python -m src.models.train` and `python src/models/train.py`
    import sys

    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    main()
