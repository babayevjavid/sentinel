# Project Sentinel — Web Version

Browser-based version of Sentinel. The Python backend runs YOLO + color
detection locally and streams results to the browser over WebSocket.
The browser handles the camera, canvas overlays, Web Speech (TTS), and
MediaPipe finger-paint — no heavy ML runs in the browser.

## Setup

```bash
# 1. Install web dependencies (from the sentinel root)
pip install -r web/requirements-web.txt

# 2. Make sure the original sentinel dependencies are installed
pip install -r requirements.txt

# 3. Run the Python app at least once first (downloads the hand model)
python main.py --help        # Ctrl-C immediately, just needs to boot
```

## Run

```bash
cd sentinel/web
uvicorn app:app --reload
```

Then open **http://localhost:8000** in your browser.

## Modes

| Key | Mode      | What it does                                                 |
|-----|-----------|--------------------------------------------------------------|
| `1` | Sentinel  | Red boxes on danger objects (car / person / fire) + voice    |
| `2` | Draw      | Finger paint — index to draw, index+middle to erase          |
| `3` | Describe  | Green boxes on all detected objects                          |
| `V` | —         | (Sentinel / Describe mode) Request a full AI scene narration |
| `X` | —         | Clear ink canvas                                             |
| `D` | —         | Toggle voice on / off                                        |

## How it works

```
Browser                          Python server (FastAPI)
──────────────────               ──────────────────────────────────
getUserMedia → <video>
                                 uvicorn app:app
captureCanvas.toDataURL()
──── base64 JPEG + mode ────►   Sentinel.analyze_frame()
                                 Sentinel.get_color()
◄─── {hits, objects, color} ──── JSON response
drawBox() on <canvas>
Web Speech API TTS
                                 (describe_now mode only)
──── base64 + "describe_now" ►  describe_scene()
◄─── {description: "..."} ──────
```

## Notes

- The first startup may take a few seconds while YOLO loads.
- DRAW mode works fully offline (MediaPipe JS is loaded from CDN once).
- `V` / Describe requires an internet connection only if you set `--openai-key`
  in the Python app; otherwise the local heuristic description is used.
