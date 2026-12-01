#!/usr/bin/env python3
"""Evaluation suite: metrics, confusion matrices, FP ablation, latency benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from src.engine.fusion import FusionEngine
from src.models.baseline import HeuristicFaceClassifier, HeuristicHandClassifier
from src.models.inference import StreamPredictor, load_face_predictor, load_hand_predictor
from src.models.train import load_feature_csv
from src.utils import load_config, project_root, resolve_path


def _ensure_results_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_confusion(y_true, y_pred, labels, title: str, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_model_comparison(metrics: dict, out_path: Path) -> None:
    rows = []
    for stream, models in metrics.items():
        for model_name, m in models.items():
            rows.append(
                {
                    "stream": stream,
                    "model": model_name,
                    "macro_f1": m["macro_f1"],
                    "accuracy": m["accuracy"],
                }
            )
    df = pd.DataFrame(rows)
    plt.figure(figsize=(9, 5))
    sns.barplot(data=df, x="model", y="macro_f1", hue="stream")
    plt.ylim(0, 1.05)
    plt.title("Macro-F1 Model Comparison")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def evaluate_classifier(
    name: str,
    predictor: StreamPredictor,
    X: np.ndarray,
    y: np.ndarray,
    labels: list[str],
) -> dict:
    preds = []
    probas = []
    for row in X:
        label, conf, proba = predictor.predict(row)
        preds.append(label)
        # align proba to labels order
        p = np.zeros(len(labels), dtype=np.float64)
        for i, c in enumerate(predictor.classes):
            if c in labels:
                p[labels.index(c)] = proba[i]
        probas.append(p)
    preds = np.asarray(preds)
    probas = np.asarray(probas)

    return {
        "name": name,
        "accuracy": float(accuracy_score(y, preds)),
        "precision": float(precision_score(y, preds, average="macro", zero_division=0)),
        "recall": float(recall_score(y, preds, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y, preds, average="macro", zero_division=0)),
        "report": classification_report(y, preds, labels=labels, zero_division=0),
        "y_pred": preds,
        "probas": probas,
    }


def false_positive_ablation(
    hand_X: np.ndarray,
    face_X: np.ndarray,
    hand_y: np.ndarray,
    face_y: np.ndarray,
    hand_pred: StreamPredictor,
    face_pred: StreamPredictor,
    config: dict,
) -> dict:
    """
    Simulate distractor sequences: non-neutral hands with neutral faces.
    Compare raw hand firing vs configured fusion mode (hand or compound).
    """
    neutral_face_rows = face_X[face_y == "neutral"]
    if len(neutral_face_rows) == 0:
        neutral_face_rows = face_X
    active_hand_rows = hand_X[hand_y != "neutral"]
    if len(active_hand_rows) == 0:
        active_hand_rows = hand_X

    n = min(200, len(active_hand_rows), len(neutral_face_rows))
    rng = np.random.default_rng(int(config.get("seed", 42)))
    h_idx = rng.choice(len(active_hand_rows), size=n, replace=True)
    f_idx = rng.choice(len(neutral_face_rows), size=n, replace=True)

    fusion_cfg = config.get("fusion", {})
    engine = FusionEngine(config)
    # Compound-gated engine for ablation contrast
    compound_cfg = dict(config)
    compound_cfg["fusion"] = dict(fusion_cfg)
    compound_cfg["fusion"]["mode"] = "compound"
    compound_engine = FusionEngine(compound_cfg)

    hand_only_triggers = 0
    compound_triggers = 0
    cooldown = float(fusion_cfg.get("cooldown_seconds", 1.5))

    last_hand_only = -1e9
    for i in range(n):
        h_label, h_conf, _ = hand_pred.predict(active_hand_rows[h_idx[i]])
        f_label, f_conf, _ = face_pred.predict(neutral_face_rows[f_idx[i]])

        t = i * 0.033
        if (
            h_label != "neutral"
            and h_conf >= float(config.get("confidence", {}).get("hand_min", 0.55))
            and (t - last_hand_only) >= cooldown
        ):
            hand_only_triggers += 1
            last_hand_only = t

        decision = compound_engine.update(
            hand_label=h_label,
            hand_confidence=h_conf,
            face_label=f_label,
            face_confidence=f_conf,
            timestamp=t,
        )
        if decision.triggered:
            compound_triggers += 1

        # Keep configured engine warm for latency-style consistency (unused count)
        engine.update(h_label, h_conf, f_label, f_conf, timestamp=t)

    return {
        "n_frames": n,
        "hand_only_false_triggers": hand_only_triggers,
        "hand_only_false_trigger_rate": hand_only_triggers / max(n, 1),
        "compound_false_triggers": compound_triggers,
        "compound_false_trigger_rate": compound_triggers / max(n, 1),
        "reduction_ratio": 1.0
        - (compound_triggers / hand_only_triggers if hand_only_triggers else 0.0),
    }


def latency_benchmark(hand_pred: StreamPredictor, face_pred: StreamPredictor, Xh, Xf, out_path: Path) -> dict:
    n = min(100, len(Xh), len(Xf))
    hand_ms = []
    face_ms = []
    for i in range(n):
        t0 = time.perf_counter()
        hand_pred.predict(Xh[i])
        hand_ms.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        face_pred.predict(Xf[i])
        face_ms.append((time.perf_counter() - t0) * 1000)

    fusion_ms = []
    engine = FusionEngine(load_config())
    for i in range(n):
        hl, hc, _ = hand_pred.predict(Xh[i])
        fl, fc, _ = face_pred.predict(Xf[i])
        t0 = time.perf_counter()
        engine.update(hl, hc, fl, fc, timestamp=i * 0.033)
        fusion_ms.append((time.perf_counter() - t0) * 1000)

    stats = {
        "hand_infer_ms_mean": float(np.mean(hand_ms)),
        "face_infer_ms_mean": float(np.mean(face_ms)),
        "fusion_ms_mean": float(np.mean(fusion_ms)),
        "est_fps": float(1000.0 / (np.mean(hand_ms) + np.mean(face_ms) + np.mean(fusion_ms) + 1e-6)),
    }

    plt.figure(figsize=(7, 4))
    plt.bar(
        ["hand", "face", "fusion"],
        [stats["hand_infer_ms_mean"], stats["face_infer_ms_mean"], stats["fusion_ms_mean"]],
        color=["#4C78A8", "#F58518", "#54A24B"],
    )
    plt.ylabel("ms / frame")
    plt.title("Latency Breakdown")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return stats


def plot_roc_pr(y_true, probas, labels, out_dir: Path, prefix: str) -> None:
    y_bin = label_binarize(y_true, classes=labels)
    if y_bin.shape[1] == 1:
        return
    # ROC one-vs-rest micro
    try:
        fpr, tpr, _ = roc_curve(y_bin.ravel(), probas.ravel())
        auc = roc_auc_score(y_bin, probas, average="macro", multi_class="ovr")
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"micro-average (macro AUC={auc:.3f})")
        plt.plot([0, 1], [0, 1], "k--")
        plt.xlabel("FPR")
        plt.ylabel("TPR")
        plt.title(f"{prefix} ROC")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"{prefix}_roc.png", dpi=200)
        plt.close()
    except ValueError:
        pass

    try:
        precision, recall, _ = precision_recall_curve(y_bin.ravel(), probas.ravel())
        plt.figure(figsize=(6, 5))
        plt.plot(recall, precision)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"{prefix} PR")
        plt.tight_layout()
        plt.savefig(out_dir / f"{prefix}_pr.png", dpi=200)
        plt.close()
    except ValueError:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--hand-csv", type=Path, default=None)
    parser.add_argument("--face-csv", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    results_dir = _ensure_results_dir(resolve_path(config["paths"]["results_dir"]))

    hand_csv = resolve_path(args.hand_csv or config["paths"]["hand_data"])
    face_csv = resolve_path(args.face_csv or config["paths"]["face_data"])
    Xh, yh = load_feature_csv(hand_csv)
    Xf, yf = load_feature_csv(face_csv)

    hand_labels = config["hand_classes"]
    face_labels = config["face_classes"]

    # Baseline
    hand_base = StreamPredictor(stream="hand", use_baseline=True, classes=hand_labels)
    face_base = StreamPredictor(stream="face", use_baseline=True, classes=face_labels)

    # Best ML (fallback to baseline if missing)
    hand_artifact = resolve_path(config["paths"]["hand_model"])
    face_artifact = resolve_path(config["paths"]["face_model"])
    hand_ml = (
        load_hand_predictor(hand_artifact, classes=hand_labels)
        if hand_artifact.exists()
        else hand_base
    )
    face_ml = (
        load_face_predictor(face_artifact, classes=face_labels)
        if face_artifact.exists()
        else face_base
    )

    comparison = {"hand": {}, "face": {}}

    for stream, X, y, labels, base, ml, cm_name in [
        ("hand", Xh, yh, hand_labels, hand_base, hand_ml, "confusion_matrix_hand.png"),
        ("face", Xf, yf, face_labels, face_base, face_ml, "confusion_matrix_face.png"),
    ]:
        base_m = evaluate_classifier(f"{stream}_baseline", base, X, y, labels)
        ml_m = evaluate_classifier(f"{stream}_ml", ml, X, y, labels)
        comparison[stream]["baseline"] = {
            k: base_m[k] for k in ("accuracy", "precision", "recall", "macro_f1")
        }
        comparison[stream]["ml_best"] = {
            k: ml_m[k] for k in ("accuracy", "precision", "recall", "macro_f1")
        }
        plot_confusion(y, ml_m["y_pred"], labels, f"{stream} ML Confusion", results_dir / cm_name)
        plot_roc_pr(y, ml_m["probas"], labels, results_dir, f"{stream}")
        print(f"\n=== {stream.upper()} Baseline ===\n{base_m['report']}")
        print(f"=== {stream.upper()} ML ({ml.model_type}) ===\n{ml_m['report']}")

    plot_model_comparison(comparison, results_dir / "model_comparison.png")

    fp = false_positive_ablation(Xh, Xf, yh, yf, hand_ml, face_ml, config)
    latency = latency_benchmark(hand_ml, face_ml, Xh, Xf, results_dir / "latency_breakdown.png")

    summary = {
        "comparison": comparison,
        "false_positive_ablation": fp,
        "latency": latency,
    }
    out_json = results_dir / "evaluation_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== False-Positive Ablation ===")
    print(json.dumps(fp, indent=2))
    print("\n=== Latency ===")
    print(json.dumps(latency, indent=2))
    print(f"\n[ok] wrote plots + {out_json}")


if __name__ == "__main__":
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    main()
