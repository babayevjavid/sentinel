"""
Project Sentinel — web version.
FastAPI backend: serves the static site and streams YOLO + color results
over WebSocket to the browser.

Run:
    cd sentinel/web
    pip install -r requirements-web.txt
    uvicorn app:app --reload
"""

from __future__ import annotations

import base64
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

# Parent directory contains main.py and describe_scene.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from describe_scene import describe_scene  # noqa: E402
from main import Sentinel  # noqa: E402

_sentinel: Sentinel | None = None


def get_sentinel() -> Sentinel:
    global _sentinel
    if _sentinel is None:
        _sentinel = Sentinel()
    return _sentinel


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("\n[SENTINEL-WEB] Loading YOLO model…")
    get_sentinel()
    print("[SENTINEL-WEB] Ready →  http://localhost:8000\n")
    yield
    if _sentinel is not None:
        _sentinel.stop()


app = FastAPI(title="Project Sentinel Web", lifespan=lifespan)


# ── Hand model ────────────────────────────────────────────────────────────────

@app.get("/models/hand_landmarker.task")
async def hand_model() -> FileResponse:
    """Serve the cached MediaPipe hand landmarker model to the browser."""
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "SentinelModels" / "hand_landmarker.task",
        Path(__file__).parent / "models" / "hand_landmarker.task",
    ]
    for path in candidates:
        if path.exists() and path.stat().st_size > 100_000:
            return FileResponse(str(path), media_type="application/octet-stream")
    return HTMLResponse(
        "<h2>Hand model not found.</h2>"
        "<p>Run <code>python main.py</code> once to download it, then restart the server.</p>",
        status_code=404,
    )


# ── WebSocket ─────────────────────────────────────────────────────────────────

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    sentinel = get_sentinel()
    try:
        while True:
            raw = await ws.receive_text()
            payload: dict = json.loads(raw)
            mode: str = payload.get("mode", "sentinel")
            frame_b64: str = payload.get("frame", "")

            if not frame_b64:
                await ws.send_text(json.dumps({"error": "no frame"}))
                continue

            img_bytes = base64.b64decode(frame_b64)
            arr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                await ws.send_text(json.dumps({"error": "decode failed"}))
                continue

            danger, scene = sentinel.analyze_frame(frame)
            color = sentinel.get_color(frame)

            out: dict = {
                "color": color,
                "hits": _detections_to_json(danger),
                "objects": _detections_to_json(scene),
            }

            if mode == "describe_now":
                out["description"] = describe_scene(frame, scene, color)

            await ws.send_text(json.dumps(out))

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        print(f"[SENTINEL-WEB] WebSocket error: {exc}")


def _detections_to_json(hits) -> list[dict]:
    return [
        {
            "name": h.name,
            "confidence": round(float(h.confidence), 3),
            "area_ratio": round(float(h.area_ratio), 4),
            "x1": float(h.xyxy[0]),
            "y1": float(h.xyxy[1]),
            "x2": float(h.xyxy[2]),
            "y2": float(h.xyxy[3]),
        }
        for h in hits
    ]


# ── Static site (must be last so API routes take priority) ────────────────────

app.mount(
    "/",
    StaticFiles(directory=str(Path(__file__).parent / "static"), html=True),
    name="static",
)
