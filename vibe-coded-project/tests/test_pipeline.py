"""End-to-end headless pipeline test using synthetic feature CSVs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.engine.executor import ActionExecutor
from src.engine.fusion import FusionEngine
from src.models.baseline import HeuristicFaceClassifier, HeuristicHandClassifier
from src.models.inference import StreamPredictor
from src.utils import load_config, project_root


ROOT = project_root()


@pytest.fixture(scope="module")
def synthetic_csvs(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth")
    script = ROOT / "scripts" / "generate_synthetic_data.py"
    subprocess.run(
        [sys.executable, str(script), "--out-dir", str(out), "--n-per-class", "40", "--seed", "0"],
        check=True,
        cwd=str(ROOT),
    )
    hand = out / "hand_features.csv"
    face = out / "face_features.csv"
    assert hand.exists() and face.exists()
    return hand, face


def test_synthetic_csv_shapes(synthetic_csvs):
    hand, face = synthetic_csvs
    hdf = pd.read_csv(hand)
    fdf = pd.read_csv(face)
    assert "label" in hdf.columns and "label" in fdf.columns
    assert hdf.shape[1] == 94  # 93 features + label
    assert fdf.shape[1] == 57  # 56 features + label
    assert set(hdf["label"].unique()) >= {"fist", "open_palm", "neutral"}
    assert set(fdf["label"].unique()) >= {"neutral", "eyebrow_raise", "mouth_open"}


def test_baseline_inference_on_synthetic(synthetic_csvs):
    hand, face = synthetic_csvs
    hdf = pd.read_csv(hand)
    fdf = pd.read_csv(face)
    Xh = hdf.drop(columns=["label"]).to_numpy()
    Xf = fdf.drop(columns=["label"]).to_numpy()

    hand_clf = StreamPredictor(stream="hand", use_baseline=True)
    face_clf = StreamPredictor(stream="face", use_baseline=True)

    h_label, h_conf, h_proba = hand_clf.predict(Xh[0])
    f_label, f_conf, f_proba = face_clf.predict(Xf[0])
    assert isinstance(h_label, str) and h_conf >= 0
    assert isinstance(f_label, str) and f_conf >= 0
    assert h_proba.shape[0] == len(hand_clf.classes)
    assert f_proba.shape[0] == len(face_clf.classes)


def test_fusion_and_executor_dry_run_pipeline(synthetic_csvs):
    config = load_config()
    config = dict(config)
    config["fusion"] = dict(config["fusion"])
    config["fusion"]["mode"] = "hand"
    config["fusion"]["window_size"] = 1
    config["fusion"]["consistency_threshold"] = 1
    config["fusion"]["cooldown_seconds"] = 0.0
    config["executor"] = dict(config["executor"])
    config["executor"]["dry_run"] = True

    engine = FusionEngine(config)
    executor = ActionExecutor(config)

    # Hand pose alone should trigger (no face unlock)
    decision = engine.update("peace", 0.99, "neutral", 0.99, timestamp=0.0)
    assert decision.triggered is True
    result = executor.execute(decision.action)
    assert result.startswith("DRY_RUN:")


def test_heuristic_classes_cover_config():
    config = load_config()
    hand = HeuristicHandClassifier(config["hand_classes"])
    face = HeuristicFaceClassifier(config["face_classes"])
    assert hand.classes == config["hand_classes"]
    assert face.classes == config["face_classes"]
    # smoke predict
    assert hand.predict(np.zeros((1, 93)))[0] in hand.classes
    assert face.predict(np.zeros((1, 56)))[0] in face.classes


def test_eyebrow_raise_subtle_and_calibrated():
    from src.perception.features import BLENDSHAPE_NAMES

    idx = {n: i for i, n in enumerate(BLENDSHAPE_NAMES)}
    face = HeuristicFaceClassifier()

    # Subtle uncalibrated eyebrow raise (previously failed <0.35 cutoff)
    subtle = np.zeros(56, dtype=np.float64)
    subtle[idx["browInnerUp"]] = 0.25
    subtle[55] = 0.36
    assert face.predict(subtle)[0] == "eyebrow_raise"

    # Calibrated against a resting face with elevated baseline
    resting = np.zeros(56, dtype=np.float64)
    resting[idx["browInnerUp"]] = 0.15
    resting[55] = 0.38
    for _ in range(15):
        done = face.update_calibration(resting, warmup_frames=15)
    assert done is True
    assert face.predict(resting)[0] == "neutral"

    raised = resting.copy()
    raised[idx["browInnerUp"]] = 0.32
    raised[55] = 0.42
    assert face.predict(raised)[0] == "eyebrow_raise"
