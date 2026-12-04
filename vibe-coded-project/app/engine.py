"""Background QThread running camera + MultimodalTracker + AssistantCore."""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from src.engine.assistant import AssistantCore
from src.models.custom_gestures import SampleRecorder, SampleStore
from src.perception.camera import open_camera
from src.perception.overlay import draw_face_mesh_sparse, draw_hand_skeleton
from src.perception.tracker import MultimodalTracker
from src.profile import Profile
from src.utils import load_config

log = logging.getLogger(__name__)
PREVIEW_WIDTH = 720
STATE_INTERVAL = 1.0 / 15.0


class EngineThread(QThread):
    """Runs the camera loop off the UI thread; communicates via Qt signals."""

    frame_ready = Signal(QImage)
    state_changed = Signal(dict)
    log_message = Signal(str)
    running_changed = Signal(bool)
    recording_progress = Signal(str, int, int)
    recording_finished = Signal(str, int)
    error = Signal(str)

    def __init__(self, profile: Profile, samples: SampleStore) -> None:
        super().__init__()
        self._profile = profile
        self._samples = samples
        self._lock = threading.Lock()
        self._pending: Optional[tuple[Profile, bool]] = None
        self._stop_flag = False
        self._reset_face_flag = False
        self._recorder: Optional[SampleRecorder] = None
        self._record_start = 0.0
        self.preview_enabled = True

    def start_engine(self) -> None:
        if not self.isRunning():
            self._stop_flag = False
            self.start()

    def stop_engine(self, wait: bool = True) -> None:
        self._stop_flag = True
        if wait:
            self.wait(5000)

    def update_profile(self, profile: Profile, reload_models: bool = False) -> None:
        with self._lock:
            prev_reload = self._pending[1] if self._pending else False
            self._pending = (profile, reload_models or prev_reload)
            self._profile = profile

    def recalibrate_face(self) -> None:
        with self._lock:
            self._reset_face_flag = True

    def start_recording(self, gesture: str, count: int = 200, delay: float = 3.0) -> None:
        with self._lock:
            self._recorder = SampleRecorder(gesture, count)
            self._record_start = time.monotonic() + delay
        self.start_engine()

    def run(self) -> None:
        with self._lock:
            prof = self._profile
        s = prof.settings

        try:
            cfg = load_config()
        except Exception:
            cfg = {}
        paths = cfg.get("paths", {})
        conf = cfg.get("confidence", {})

        try:
            cap = open_camera(preferred=s.camera, target_fps=s.target_fps)
        except RuntimeError as exc:
            self.error.emit(str(exc))
            self.running_changed.emit(False)
            return

        core = AssistantCore(prof, on_log=self.log_message.emit)
        self.running_changed.emit(True)

        fps = 0.0
        prev = time.perf_counter()
        last_state_emit = 0.0
        t0 = time.time()

        try:
            with MultimodalTracker(
                hand_model_path=paths.get("hand_landmarker"),
                face_model_path=paths.get("face_landmarker"),
                min_hand_detection_confidence=float(conf.get("hand_detection", 0.7)),
                min_hand_presence_confidence=float(conf.get("hand_presence", 0.5)),
                min_tracking_confidence=float(conf.get("hand_tracking", 0.5)),
                min_face_detection_confidence=float(conf.get("face_detection", 0.5)),
                min_face_presence_confidence=float(conf.get("face_presence", 0.5)),
                detect_max_dim=s.detect_max_dim,
            ) as tracker:
                while not self._stop_flag:
                    with self._lock:
                        pending = self._pending
                        self._pending = None
                        reset_face = self._reset_face_flag
                        self._reset_face_flag = False
                        recorder = self._recorder
                        rec_start = self._record_start

                    if pending is not None:
                        new_prof, reload_models = pending
                        core.reload_profile(new_prof, reload_models=reload_models)
                    if reset_face:
                        core.reset_face_calibration()
                        self.log_message.emit("Face baseline calibration reset.")

                    ok, frame = cap.read()
                    if not ok:
                        continue
                    frame = cv2.flip(frame, 1)
                    ts = time.time() - t0
                    perc = tracker.process(frame, timestamp_ms=int(ts * 1000))

                    # Sample recording mode
                    if recorder is not None:
                        now_mono = time.monotonic()
                        if now_mono < rec_start:
                            rem = rec_start - now_mono
                            self.recording_progress.emit(
                                f"Get ready for '{recorder.gesture}': {rem:.1f}s...",
                                0,
                                recorder.target_count,
                            )
                        else:
                            if perc.hand_present and perc.hand_landmarks is not None:
                                recorder.add(perc.hand_landmarks)
                            self.recording_progress.emit(
                                f"Recording '{recorder.gesture}': {len(recorder.frames)}/{recorder.target_count}",
                                len(recorder.frames),
                                recorder.target_count,
                            )
                            if recorder.done:
                                total = self._samples.add_samples(
                                    recorder.gesture, recorder.to_array()
                                )
                                with self._lock:
                                    self._recorder = None
                                self.recording_finished.emit(recorder.gesture, total)
                        state = None
                    else:
                        state = core.process_perception(perc, ts)
                        for ev in state.triggered_events or []:
                            self.log_message.emit(
                                f"TRIGGER [{ev.trigger}] {ev.gesture} ({ev.hand}, face={ev.face}) -> {ev.macro}"
                            )

                    now_perf = time.perf_counter()
                    dt = max(now_perf - prev, 1e-6)
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt
                    prev = now_perf

                    if self.preview_enabled:
                        vis = frame.copy()
                        if perc.hand_landmarks_norm is not None:
                            draw_hand_skeleton(vis, perc.hand_landmarks_norm)
                        if perc.face_landmarks_norm is not None:
                            draw_face_mesh_sparse(vis, perc.face_landmarks_norm)
                        h, w = vis.shape[:2]
                        if w > PREVIEW_WIDTH:
                            scale = PREVIEW_WIDTH / float(w)
                            vis = cv2.resize(
                                vis,
                                (PREVIEW_WIDTH, max(1, int(h * scale))),
                                interpolation=cv2.INTER_AREA,
                            )
                        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
                        rh, rw, rc = rgb.shape
                        qimg = QImage(
                            rgb.data, rw, rh, rc * rw, QImage.Format.Format_RGB888
                        ).copy()
                        self.frame_ready.emit(qimg)

                    if state is not None and (now_perf - last_state_emit) >= STATE_INTERVAL:
                        last_state_emit = now_perf
                        self.state_changed.emit(
                            {
                                "fps": fps,
                                "hand_label": state.hand_label,
                                "hand_confidence": state.hand_confidence,
                                "handedness": state.handedness,
                                "stable_hand": state.stable_hand or "-",
                                "face_label": state.face_label,
                                "face_confidence": state.face_confidence,
                                "face_calibrated": state.face_calibrated,
                                "hold_progress": state.hold_progress,
                            }
                        )
        except Exception as exc:
            log.exception("Engine error")
            self.error.emit(str(exc))
        finally:
            cap.release()
            core.shutdown()
            self.running_changed.emit(False)
