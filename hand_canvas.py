"""
Finger painting on a persistent BGRA overlay (MediaPipe Hand Landmarker task).

Gestures (first hand, palm roughly toward camera):
  - Index extended only → draw (index tip).
  - Index + middle extended, ring/pinky down → erase (clears alpha along stroke).

Uses the MediaPipe *tasks* API (compatible with mediapipe 0.10.30+). The model
file is cached under %LOCALAPPDATA%\\SentinelModels to avoid non-ASCII path
issues with the native runtime on some Windows setups.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)


@contextlib.contextmanager
def _mediapipe_safe_cwd() -> Iterator[None]:
    """Mediapipe native code may require an ASCII cwd on some Windows setups."""
    old = os.getcwd()
    tmp = os.environ.get("TEMP") or tempfile.gettempdir()
    try:
        os.chdir(tmp)
        yield
    finally:
        os.chdir(old)


def _model_path() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("USERPROFILE") or str(Path.home())
    d = Path(base) / "SentinelModels"
    d.mkdir(parents=True, exist_ok=True)
    return d / "hand_landmarker.task"


def _ensure_model(path: Path) -> None:
    if path.exists() and path.stat().st_size > 1_000_000:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    tmp.replace(path)


class PaintGesture(Enum):
    NONE = auto()
    DRAW = auto()
    ERASE = auto()


@dataclass
class HandPaintState:
    gesture: PaintGesture
    tip_xy: Optional[tuple[int, int]]


def _finger_extended_y(lm, tip: int, pip: int, margin: float = 0.02) -> bool:
    return float(lm[tip].y) + margin < float(lm[pip].y)


def _classify_gesture(lm) -> PaintGesture:
    idx = _finger_extended_y(lm, 8, 6)
    mid = _finger_extended_y(lm, 12, 10)
    ring = _finger_extended_y(lm, 16, 14)
    pnk = _finger_extended_y(lm, 20, 18)

    if idx and mid and not ring and not pnk:
        return PaintGesture.ERASE
    if idx and not mid:
        return PaintGesture.DRAW
    return PaintGesture.NONE


def _index_tip_px(lm, w: int, h: int) -> tuple[int, int]:
    x = int(float(lm[8].x) * w)
    y = int(float(lm[8].y) * h)
    return max(0, min(w - 1, x)), max(0, min(h - 1, y))


def composite_bgra(bgr: np.ndarray, bgra: np.ndarray) -> np.ndarray:
    if bgra.size == 0:
        return bgr
    a = bgra[:, :, 3:4].astype(np.float32) / 255.0
    c = bgra[:, :, :3].astype(np.float32)
    f = bgr.astype(np.float32)
    out = f * (1.0 - a) + c * a
    return np.clip(out, 0, 255).astype(np.uint8)


class FingerPaintSession:
    DRAW_COLOR_BGR = (255, 128, 0)
    DRAW_THICKNESS = 5
    ERASE_THICKNESS = 35

    def __init__(self) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks.python.core.base_options import BaseOptions
            from mediapipe.tasks.python.vision import (
                HandLandmarker,
                HandLandmarkerOptions,
                RunningMode,
            )
        except ImportError as e:
            raise RuntimeError(
                "mediapipe is not installed. Run: pip install mediapipe\n"
                f"Original error: {e}"
            ) from e

        mp_path = _model_path()
        try:
            _ensure_model(mp_path)
        except OSError as e:
            raise RuntimeError(f"Could not download hand landmarker model: {e}") from e

        opts = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(mp_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.65,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._mp = mp
        with _mediapipe_safe_cwd():
            self._landmarker = HandLandmarker.create_from_options(opts)
        self._video_ms = 0
        self._canvas: Optional[np.ndarray] = None
        self._prev_draw: Optional[tuple[int, int]] = None
        self._prev_erase: Optional[tuple[int, int]] = None
        self._smooth = np.array([0.0, 0.0], dtype=np.float64)
        self._smooth_alpha = 0.35

    def close(self) -> None:
        with _mediapipe_safe_cwd():
            self._landmarker.close()

    def clear_canvas(self) -> None:
        if self._canvas is not None:
            self._canvas.fill(0)
        self._prev_draw = None
        self._prev_erase = None

    def _ensure_canvas(self, h: int, w: int) -> None:
        if self._canvas is None or self._canvas.shape[0] != h or self._canvas.shape[1] != w:
            self._canvas = np.zeros((h, w, 4), dtype=np.uint8)
            self._prev_draw = None
            self._prev_erase = None

    def process_frame(self, frame_bgr: np.ndarray) -> HandPaintState:
        h, w = frame_bgr.shape[:2]
        self._ensure_canvas(h, w)
        assert self._canvas is not None

        self._video_ms += 33
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        with _mediapipe_safe_cwd():
            res = self._landmarker.detect_for_video(mp_image, self._video_ms)

        if not res.hand_landmarks:
            self._prev_draw = None
            self._prev_erase = None
            return HandPaintState(PaintGesture.NONE, None)

        lm = res.hand_landmarks[0]
        gesture = _classify_gesture(lm)
        tx, ty = _index_tip_px(lm, w, h)

        self._smooth = self._smooth * (1.0 - self._smooth_alpha) + self._smooth_alpha * np.array(
            [tx, ty], dtype=np.float64
        )
        sx, sy = int(self._smooth[0]), int(self._smooth[1])
        sx = max(0, min(w - 1, sx))
        sy = max(0, min(h - 1, sy))

        if gesture == PaintGesture.DRAW:
            self._prev_erase = None
            if self._prev_draw is not None:
                cv2.line(
                    self._canvas,
                    self._prev_draw,
                    (sx, sy),
                    (*self.DRAW_COLOR_BGR, 255),
                    self.DRAW_THICKNESS,
                    lineType=cv2.LINE_AA,
                )
            self._prev_draw = (sx, sy)
            return HandPaintState(gesture, (sx, sy))

        if gesture == PaintGesture.ERASE:
            self._prev_draw = None
            if self._prev_erase is not None:
                # Slice [:,:,3] is non-contiguous; cv2.line requires a contiguous Mat.
                ch = np.ascontiguousarray(self._canvas[:, :, 3])
                cv2.line(
                    ch,
                    self._prev_erase,
                    (sx, sy),
                    0,
                    self.ERASE_THICKNESS,
                    lineType=cv2.LINE_AA,
                )
                self._canvas[:, :, 3] = ch
            self._prev_erase = (sx, sy)
            return HandPaintState(gesture, (sx, sy))

        self._prev_draw = None
        self._prev_erase = None
        return HandPaintState(PaintGesture.NONE, (sx, sy))

    def composite(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        self._ensure_canvas(h, w)
        assert self._canvas is not None
        return composite_bgra(frame_bgr, self._canvas)

    def draw_hud(self, frame_bgr: np.ndarray, state: HandPaintState) -> None:
        gtxt = {PaintGesture.NONE: "hand: —", PaintGesture.DRAW: "hand: DRAW", PaintGesture.ERASE: "hand: ERASE"}[
            state.gesture
        ]
        cv2.putText(
            frame_bgr,
            gtxt,
            (10, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (180, 255, 180),
            2,
            cv2.LINE_AA,
        )
        if state.tip_xy is not None:
            cv2.circle(frame_bgr, state.tip_xy, 8, (0, 255, 255), 2, cv2.LINE_AA)
