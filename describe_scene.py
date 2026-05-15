"""
Structured scene description: local heuristics + optional OpenAI vision.

Output sections: PLACE → LAYOUT & CONTENTS → DETAILS (center color, lighting).
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from typing import Any, Optional, Protocol

import cv2
import numpy as np


class SceneObject(Protocol):
    name: str
    confidence: float
    area_ratio: float
    xyxy: tuple[float, float, float, float]


def _quadrant(cx: float, cy: float, w: int, h: int) -> str:
    vx = "left" if cx < w * 0.38 else "right" if cx > w * 0.62 else "center"
    vy = "upper" if cy < h * 0.38 else "lower" if cy > h * 0.62 else "mid"
    if vx == "center" and vy == "mid":
        return "center"
    return f"{vy} {vx}"


def _place_from_frame(frame_bgr: np.ndarray) -> str:
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l = lab[:, :, 0].astype(np.float32)
    l_mean = float(l.mean())
    l_std = float(l.std())

    if l_mean < 55:
        base = "The view looks quite dark, like a dim indoor space or night-time."
    elif l_mean < 100:
        base = "Lighting is moderate — typical of an indoor room with normal ambient light."
    elif l_mean < 170:
        base = "The scene is fairly bright, possibly well-lit indoors or daylight mixed with interior."
    else:
        base = "The frame is very bright — strong daylight, a lamp close to the lens, or an overexposed patch."

    if l_std < 25:
        base += " The image is visually flat with little contrast between regions."
    elif l_std > 55:
        base += " Contrast is high: distinct bright and dark regions (windows, objects, or shadows)."

    return base


def _layout_from_objects(objects: list[SceneObject], w: int, h: int) -> str:
    if not objects:
        return "No confident objects were segmented in this frame — mostly background or generic surfaces."

    parts: list[str] = []
    for o in objects[:8]:
        x1, y1, x2, y2 = o.xyxy
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        q = _quadrant(cx, cy, w, h)
        parts.append(
            f"a {o.name} ({q}, about {o.area_ratio * 100:.1f}% of the frame, confidence {o.confidence:.0%})"
        )

    extra = f" plus {len(objects) - 8} more smaller detections." if len(objects) > 8 else ""
    return "Visible things include " + ", ".join(parts) + "." + extra


def _frame_mood_hsv(frame_bgr: np.ndarray) -> tuple[float, float, float]:
    small = cv2.resize(frame_bgr, (0, 0), fx=0.25, fy=0.25)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    flat = hsv.reshape(-1, 3)
    return tuple(float(x) for x in flat.mean(axis=0))


def build_local_description(
    frame_bgr: np.ndarray,
    objects: list[SceneObject],
    center_color: str,
) -> str:
    h, w = frame_bgr.shape[:2]
    place = _place_from_frame(frame_bgr)
    layout = _layout_from_objects(objects, w, h)
    mh, ms, mv = _frame_mood_hsv(frame_bgr)
    details = (
        f"The center patch reads as {center_color}. "
        f"Overall hue mood is around {mh:.0f} hue (0–179 OpenCV scale) with saturation {ms:.0f} and value {mv:.0f}."
    )
    return (
        "PLACE:\n"
        + place
        + "\n\nLAYOUT & CONTENTS:\n"
        + layout
        + "\n\nDETAILS:\n"
        + details
    )


def try_openai_describe(
    frame_bgr: np.ndarray,
    *,
    api_key: str | None,
    model: str = "gpt-4o-mini",
) -> Optional[str]:
    """If ``api_key`` is set, return model text; on failure return ``None``."""
    if not api_key:
        return None

    ok, enc = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
    if not ok:
        return None
    b64 = base64.b64encode(enc.tobytes()).decode("ascii")

    prompt = (
        "You are assisting a wearable camera user. In three labeled sections "
        "(PLACE, LAYOUT & CONTENTS, DETAILS), describe what the image likely shows. "
        "PLACE: type of environment and lighting. LAYOUT & CONTENTS: main objects and where they sit "
        "in the frame. DETAILS: colors, materials, activities, or safety-relevant cues. "
        "Be concise; do not invent precise brands or text you cannot read."
    )
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": 500,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
    }
    body = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw = resp.read().decode("utf-8")
    except (urllib.error.URLError, OSError):
        return None

    try:
        data = json.loads(raw)
        return str(data["choices"][0]["message"]["content"]).strip()
    except (KeyError, ValueError, IndexError, TypeError):
        return None


def describe_scene(
    frame_bgr: np.ndarray,
    objects: list[SceneObject],
    center_color: str,
    *,
    openai_key: str | None = None,
    openai_model: str = "gpt-4o-mini",
) -> str:
    """Structured description; uses OpenAI when key is available and the call succeeds."""
    key = openai_key or os.environ.get("OPENAI_API_KEY")
    ai = try_openai_describe(frame_bgr, api_key=key, model=openai_model)
    if ai:
        return ai
    return build_local_description(frame_bgr, objects, center_color)
