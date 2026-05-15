"""
Project Sentinel — modular webcam vision prototype.

Uses OpenCV for capture, Ultralytics YOLO11n for detection, HSV + webcolors
for center-patch color naming, and pyttsx3 for voice feedback on a worker
thread so the preview stays responsive.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from enum import IntEnum

import cv2
import numpy as np
import pyttsx3
import webcolors
from webcolors import CSS3, name_to_rgb, names as wc_names
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "yolo11n.pt"
# Fraction of frame area: bbox must be at least this large to count as "proximate"
DEFAULT_PROXIMITY_AREA_RATIO = 0.04
# Drop YOLO boxes below this confidence
DEFAULT_CONF_THRESHOLD = 0.45
# Run YOLO every N frames (reuse last boxes in between for smooth preview)
DEFAULT_INFER_EVERY_N = 2
# Require this many consecutive frames with a danger class present before alerting
DEFAULT_ALERT_STREAK_FRAMES = 3
# YOLO letterbox size (smaller = faster, slightly less accurate)
DEFAULT_IMG_SIZE = 640

CENTER_PATCH = 50
SPEECH_COOLDOWN_SEC = 4.0

DANGER_CLASS_NAMES = frozenset({"person", "car", "fire"})


class AppMode(IntEnum):
    """SENTINEL: alerts. DRAW: finger paint. DESCRIBE: structured scene narration (V)."""

    SENTINEL = 0
    DRAW = 1
    DESCRIBE = 2

_CSS3_PALETTE: list[tuple[str, tuple[int, int, int]]] = [
    (nm, name_to_rgb(nm)) for nm in wc_names(spec=CSS3)
]


def _configure_tts_engine(engine: pyttsx3.Engine) -> None:
    try:
        engine.setProperty("rate", 175)
        engine.setProperty("volume", 1.0)
    except Exception:
        pass


def _closest_css3_name(rgb: tuple[int, int, int]) -> str:
    """Nearest CSS3 named color by Euclidean distance in RGB space."""
    r, g, b = rgb
    best_name = "unknown"
    best_d = float("inf")
    for nm, (cr, cg, cb) in _CSS3_PALETTE:
        d = (cr - r) ** 2 + (cg - g) ** 2 + (cb - b) ** 2
        if d < best_d:
            best_d = d
            best_name = nm
    return best_name.replace("-", " ").title()


def _hsv_coarse_name(h: float, s: float, v: float) -> str:
    """Map mean OpenCV HSV to a short color family."""
    if v < 35:
        return "black"
    if s < 30 and v > 200:
        return "white"
    if s < 30:
        return "gray"

    hue = (h / 179.0) * 360.0

    if hue < 15 or hue >= 345:
        return "red"
    if hue < 30:
        return "orange"
    if hue < 65:
        return "yellow"
    if hue < 85:
        return "yellow-green"
    if hue < 150:
        return "green"
    if hue < 185:
        return "cyan"
    if hue < 250:
        return "blue"
    if hue < 290:
        return "purple"
    if hue < 330:
        return "magenta"
    return "red"


@dataclass
class DetectionHit:
    """Single detection considered relevant for proximity alerts."""

    name: str
    confidence: float
    area_ratio: float
    xyxy: tuple[float, float, float, float]


def _median_bgr_rgb(patch: np.ndarray) -> tuple[int, int, int]:
    """Robust center color: per-channel median BGR -> RGB uint8."""
    flat = patch.reshape(-1, 3)
    med = np.median(flat, axis=0)
    b, g, r = (int(round(float(med[0]))), int(round(float(med[1]))), int(round(float(med[2]))))
    return (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))


def _median_hsv(patch_bgr: np.ndarray) -> tuple[float, float, float]:
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    flat = hsv.reshape(-1, 3)
    med = np.median(flat, axis=0)
    return float(med[0]), float(med[1]), float(med[2])


class Sentinel:
    """
    Modular vision helper: object detection, center color, and TTS.

    TTS runs on a dedicated thread so ``speak()`` returns immediately after
    passing the utterance through a queue (subject to cooldown).
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL,
        proximity_area_ratio: float = DEFAULT_PROXIMITY_AREA_RATIO,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        imgsz: int = DEFAULT_IMG_SIZE,
        danger_classes: frozenset[str] | None = None,
        device: str | None = None,
    ) -> None:
        self.proximity_area_ratio = proximity_area_ratio
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.danger_classes = danger_classes or DANGER_CLASS_NAMES
        self._model = YOLO(model_path)
        if device:
            self._model.to(device)

        self._last_spoken: dict[str, float] = {}
        self._tts_queue: queue.Queue[str | None] = queue.Queue()
        self._tts_thread = threading.Thread(target=self._tts_worker, name="sentinel-tts", daemon=True)
        self._tts_stop = threading.Event()
        self._tts_thread.start()

    def _tts_worker(self) -> None:
        engine = pyttsx3.init()
        _configure_tts_engine(engine)
        while not self._tts_stop.is_set():
            try:
                text = self._tts_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if text is None:
                break
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as exc:
                print(f"[SENTINEL] TTS error: {exc}", file=sys.stderr)

    def stop(self) -> None:
        """Stop the TTS worker (call before exit)."""
        self._tts_stop.set()
        self._tts_queue.put(None)
        self._tts_thread.join(timeout=3.0)

    def analyze_frame(self, frame: np.ndarray) -> tuple[list[DetectionHit], list[DetectionHit]]:
        """
        Single YOLO pass: proximate danger hits + broader scene objects for description.
        """
        h, w = frame.shape[:2]
        frame_area = float(h * w)
        if frame_area <= 0:
            return [], []

        scene_conf = min(0.28, max(0.22, self.conf_threshold - 0.17))
        results = self._model.predict(
            source=frame,
            verbose=False,
            imgsz=self.imgsz,
            conf=float(scene_conf),
        )
        all_hits: list[DetectionHit] = []
        if not results:
            return [], []

        r0 = results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return [], []

        names: dict[int, str] = r0.names if isinstance(r0.names, dict) else dict(r0.names)  # type: ignore[arg-type]

        for box in r0.boxes:
            cls_id = int(box.cls.item())
            label = names.get(cls_id, str(cls_id)).lower()
            conf = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy.cpu().numpy().reshape(-1).tolist()
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            area_ratio = (bw * bh) / frame_area
            all_hits.append(
                DetectionHit(
                    name=label,
                    confidence=conf,
                    area_ratio=area_ratio,
                    xyxy=(float(x1), float(y1), float(x2), float(y2)),
                )
            )

        danger = [
            h
            for h in all_hits
            if h.name in self.danger_classes
            and h.area_ratio >= self.proximity_area_ratio
            and h.confidence >= self.conf_threshold
        ]
        scene = sorted(
            (h for h in all_hits if h.area_ratio >= 0.0008 and h.confidence >= scene_conf),
            key=lambda x: -x.area_ratio,
        )[:18]
        return danger, scene

    def detect_objects(self, frame: np.ndarray) -> list[DetectionHit]:
        """Danger-class proximate hits (delegates to :meth:`analyze_frame`)."""
        danger, _ = self.analyze_frame(frame)
        return danger

    def get_color(self, frame: np.ndarray) -> str:
        """
        Sample the ``CENTER_PATCH`` square at the frame center; use median BGR
        and median HSV to reduce glare/hot-pixel bias, then map to names.
        """
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        half = CENTER_PATCH // 2
        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(w, cx + half)
        y2 = min(h, cy + half)
        patch = frame[y1:y2, x1:x2]
        if patch.size == 0:
            return "unknown"

        rgb = _median_bgr_rgb(patch)
        try:
            webcolors.normalize_integer_triplet(rgb)
            css_name = _closest_css3_name(rgb)
        except ValueError:
            css_name = "unknown"

        mh, ms, mv = _median_hsv(patch)
        coarse = _hsv_coarse_name(mh, ms, mv)
        if ms > 70 and mv > 40:
            return coarse
        return f"{coarse} ({css_name})"

    def speak(self, text: str, *, key: str | None = None, cooldown: float = SPEECH_COOLDOWN_SEC) -> None:
        """
        Queue speech after cooldown check (non-blocking for the caller).
        """
        now = time.monotonic()
        k = key or text
        last = self._last_spoken.get(k, 0.0)
        if now - last < cooldown:
            return
        self._last_spoken[k] = now
        self._tts_queue.put(text)


def _best_hit_per_class(hits: list[DetectionHit]) -> dict[str, DetectionHit]:
    """Largest area_ratio wins per class name (for alert messaging)."""
    best: dict[str, DetectionHit] = {}
    for h in hits:
        cur = best.get(h.name)
        if cur is None or h.area_ratio > cur.area_ratio:
            best[h.name] = h
    return best


def draw_hits(frame: np.ndarray, hits: list[DetectionHit]) -> None:
    for hit in hits:
        x1, y1, x2, y2 = hit.xyxy
        p1 = (int(x1), int(y1))
        p2 = (int(x2), int(y2))
        cv2.rectangle(frame, p1, p2, (0, 0, 255), 2)
        label = f"{hit.name} {hit.confidence:.2f} ({hit.area_ratio*100:.1f}% frame)"
        cv2.putText(
            frame,
            label,
            (p1[0], max(0, p1[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )


def draw_center_patch(frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    half = CENTER_PATCH // 2
    cv2.rectangle(
        frame,
        (cx - half, cy - half),
        (cx + half, cy + half),
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )


def draw_scene_objects(frame: np.ndarray, objs: list[DetectionHit]) -> None:
    """Green boxes for general scene objects (describe mode)."""
    for o in objs:
        x1, y1, x2, y2 = o.xyxy
        p1 = (int(x1), int(y1))
        p2 = (int(x2), int(y2))
        cv2.rectangle(frame, p1, p2, (0, 200, 80), 1, cv2.LINE_AA)
        label = f"{o.name} {o.confidence:.2f}"
        cv2.putText(
            frame,
            label,
            (p1[0], max(0, p1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 120),
            1,
            cv2.LINE_AA,
        )


def _wrap_text_lines(text: str, width: int = 52, max_lines: int = 11) -> list[str]:
    out: list[str] = []
    for raw in text.replace("\r", "").split("\n"):
        line = raw.strip()
        if not line:
            if out and out[-1] != "":
                out.append("")
            continue
        while len(line) > width:
            cut = line.rfind(" ", 0, width + 1)
            if cut < width // 2:
                cut = width
            chunk = line[:cut].strip()
            if chunk:
                out.append(chunk)
            line = line[cut:].strip()
            if len(out) >= max_lines:
                return out[:max_lines]
        if line:
            out.append(line)
        if len(out) >= max_lines:
            break
    return out[:max_lines]


def draw_desc_overlay(frame: np.ndarray, lines: list[str]) -> None:
    h, _ = frame.shape[:2]
    y0 = max(100, h - 24 - len(lines) * 17)
    for i, ln in enumerate(lines):
        y = y0 + i * 17
        if y > h - 6:
            break
        if not ln:
            continue
        cv2.putText(
            frame,
            ln[:90],
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (20, 20, 20),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            ln[:90],
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )


def run_loop(
    sentinel: Sentinel,
    camera_index: int = 0,
    mirror: bool = True,
    show_fps: bool = False,
    infer_every_n: int = DEFAULT_INFER_EVERY_N,
    alert_streak: int = DEFAULT_ALERT_STREAK_FRAMES,
    enable_finger_paint: bool = True,
    openai_key: str | None = None,
    openai_model: str = "gpt-4o-mini",
) -> None:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[SENTINEL] Could not open camera index {camera_index}", file=sys.stderr)
        sys.exit(1)

    finger = None
    if enable_finger_paint:
        try:
            from hand_canvas import FingerPaintSession

            finger = FingerPaintSession()
            print("[SENTINEL] Finger paint enabled. Ink shows only in DRAW; leaving DRAW clears the canvas.")
        except (RuntimeError, ImportError) as exc:
            print(f"[SENTINEL] Finger paint disabled: {exc}", file=sys.stderr)

    print(
        "[SENTINEL] Keys: q quit | c color (SENTINEL) | d detection voice | 1 SENTINEL | 2 DRAW | 3 DESCRIBE | "
        "m cycle modes | x clear ink (DRAW) | v describe scene (DESCRIBE) | "
        f"infer every {infer_every_n}f, alert streak {alert_streak}. OpenAI: set OPENAI_API_KEY or --openai-key."
    )
    voice_detections = True
    last_color_announce = 0.0
    fps_t0 = time.perf_counter()
    frames = 0
    frame_idx = 0
    last_danger: list[DetectionHit] = []
    last_scene: list[DetectionHit] = []
    streak: defaultdict[str, int] = defaultdict(int)
    mode = AppMode.SENTINEL
    color_name = ""
    hand_state = None
    last_desc_lines: list[str] = []
    last_describe_t = 0.0

    def apply_mode(new_mode: AppMode) -> None:
        nonlocal mode
        if mode == AppMode.DRAW and new_mode != AppMode.DRAW and finger is not None:
            finger.clear_canvas()
        mode = new_mode

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[SENTINEL] Frame grab failed; exiting.", file=sys.stderr)
                break

            if mirror:
                frame = cv2.flip(frame, 1)

            display = frame.copy()

            if mode in (AppMode.SENTINEL, AppMode.DESCRIBE):
                frame_idx += 1
                n = max(1, infer_every_n)
                if (frame_idx - 1) % n == 0:
                    last_danger, last_scene = sentinel.analyze_frame(frame)

            if mode == AppMode.SENTINEL:
                color_name = sentinel.get_color(frame)
                draw_center_patch(display)
                draw_hits(display, last_danger)

                present = {h.name for h in last_danger}
                for name in sentinel.danger_classes:
                    if name in present:
                        streak[name] += 1
                    else:
                        streak[name] = 0

                best = _best_hit_per_class(last_danger)
                for name, n_streak in list(streak.items()):
                    if n_streak == alert_streak and name in best:
                        hit = best[name]
                        msg_console = (
                            f"[SENTINEL] PROXIMITY ALERT: {hit.name} "
                            f"(conf={hit.confidence:.2f}, area={hit.area_ratio*100:.1f}% of frame)"
                        )
                        print(msg_console)
                        if voice_detections:
                            if hit.name == "car":
                                sentinel.speak("Warning: vehicle approaching", key="vehicle")
                            elif hit.name == "person":
                                sentinel.speak("Warning: person detected nearby", key="person")
                            elif hit.name == "fire":
                                sentinel.speak("Warning: fire detected", key="fire")

                tip = f"Center color: {color_name}"
                cv2.putText(
                    display,
                    tip,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            elif mode == AppMode.DRAW:
                hand_state = None
                if finger is not None:
                    hand_state = finger.process_frame(frame)
            else:
                hand_state = None
                color_name = sentinel.get_color(frame)
                draw_center_patch(display)
                draw_scene_objects(display, last_scene)
                cv2.putText(
                    display,
                    "Press V — describe (place, contents, details)",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (200, 220, 255),
                    2,
                    cv2.LINE_AA,
                )
                tip2 = f"Center color: {color_name}"
                cv2.putText(
                    display,
                    tip2,
                    (10, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                if last_desc_lines:
                    draw_desc_overlay(display, last_desc_lines)

            if finger is not None and mode == AppMode.DRAW:
                display = finger.composite(display)

            if mode == AppMode.DRAW and finger is not None and hand_state is not None:
                finger.draw_hud(display, hand_state)

            if mode == AppMode.SENTINEL:
                mode_txt = "SENTINEL"
            elif mode == AppMode.DRAW:
                mode_txt = "DRAW (index=ink, index+mid=erase)"
            else:
                mode_txt = "DESCRIBE (V = narrate)"

            cv2.putText(
                display,
                f"Mode: {mode_txt}",
                (10, 86),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (200, 255, 200),
                2,
                cv2.LINE_AA,
            )

            if show_fps:
                frames += 1
                elapsed = time.perf_counter() - fps_t0
                if elapsed >= 1.0:
                    fps = frames / elapsed
                    frames = 0
                    fps_t0 = time.perf_counter()
                    cv2.putText(
                        display,
                        f"FPS: {fps:.1f}",
                        (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (200, 200, 200),
                        1,
                        cv2.LINE_AA,
                    )

            cv2.imshow("Project Sentinel", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("1"):
                apply_mode(AppMode.SENTINEL)
                print("[SENTINEL] Mode: SENTINEL")
            if key == ord("2"):
                if finger is not None:
                    apply_mode(AppMode.DRAW)
                    print("[SENTINEL] Mode: DRAW")
                else:
                    print("[SENTINEL] DRAW mode unavailable (finger paint not loaded).", file=sys.stderr)
            if key == ord("3"):
                apply_mode(AppMode.DESCRIBE)
                print("[SENTINEL] Mode: DESCRIBE")
            if key == ord("m"):
                seq = [AppMode.SENTINEL, AppMode.DESCRIBE]
                if finger is not None:
                    seq = [AppMode.SENTINEL, AppMode.DRAW, AppMode.DESCRIBE]
                try:
                    i = seq.index(mode)
                except ValueError:
                    i = 0
                apply_mode(seq[(i + 1) % len(seq)])
                print(f"[SENTINEL] Mode: {mode.name}")
            if key == ord("x"):
                if finger is not None:
                    finger.clear_canvas()
                    print("[SENTINEL] Drawing canvas cleared.")
            if key == ord("v") and mode == AppMode.DESCRIBE:
                from describe_scene import describe_scene as describe_fn

                now = time.monotonic()
                if now - last_describe_t < 1.5:
                    pass
                else:
                    last_describe_t = now
                    desc = describe_fn(
                        frame,
                        last_scene,
                        color_name,
                        openai_key=openai_key,
                        openai_model=openai_model,
                    )
                    print("\n" + "=" * 64 + "\n" + desc + "\n" + "=" * 64 + "\n")
                    last_desc_lines = _wrap_text_lines(desc, width=54, max_lines=10)
                    tts = desc.replace("\n\n", ". ").replace("\n", " ")
                    if len(tts) > 900:
                        tts = tts[:897] + "..."
                    sentinel.speak(tts, key="describe_scene", cooldown=2.0)
            if key == ord("c") and mode == AppMode.SENTINEL:
                now = time.monotonic()
                if now - last_color_announce > 1.0:
                    last_color_announce = now
                    phrase = f"Sentinel: {color_name.replace('_', ' ')} detected"
                    print(f"[SENTINEL] {phrase}")
                    sentinel.speak(phrase, key="color_manual", cooldown=1.0)
            if key == ord("d"):
                voice_detections = not voice_detections
                state = "on" if voice_detections else "off"
                print(f"[SENTINEL] Detection voice {state}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if finger is not None:
            finger.close()
        sentinel.stop()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Project Sentinel — webcam + YOLO + color + TTS")
    p.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default 0)")
    p.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Ultralytics model path or hub name")
    p.add_argument(
        "--proximity",
        type=float,
        default=DEFAULT_PROXIMITY_AREA_RATIO,
        help="Min bbox area as fraction of frame to count as proximate (default 0.04)",
    )
    p.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF_THRESHOLD,
        help="Minimum YOLO confidence (default 0.45)",
    )
    p.add_argument(
        "--infer-every",
        type=int,
        default=DEFAULT_INFER_EVERY_N,
        metavar="N",
        help="Run YOLO every N frames; reuse last boxes between runs (default 2)",
    )
    p.add_argument(
        "--alert-streak",
        type=int,
        default=DEFAULT_ALERT_STREAK_FRAMES,
        metavar="N",
        help="Consecutive frames a danger class must appear before alert (default 3)",
    )
    p.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMG_SIZE,
        help="YOLO inference image size (default 640; try 480 for speed)",
    )
    p.add_argument("--no-mirror", action="store_true", help="Do not horizontally flip the preview")
    p.add_argument("--fps", action="store_true", help="Show approximate FPS")
    p.add_argument("--device", type=str, default=None, help="Optional torch device, e.g. cuda:0 or cpu")
    p.add_argument(
        "--openai-key",
        type=str,
        default=None,
        help="OpenAI API key for richer DESCRIBE mode (else use OPENAI_API_KEY env)",
    )
    p.add_argument(
        "--openai-model",
        type=str,
        default="gpt-4o-mini",
        help="Vision-capable chat model for DESCRIBE mode",
    )
    p.add_argument(
        "--no-finger-paint",
        action="store_true",
        help="Disable MediaPipe finger drawing (Sentinel-only, fewer dependencies)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    sentinel = Sentinel(
        model_path=args.model,
        proximity_area_ratio=args.proximity,
        conf_threshold=args.conf,
        imgsz=args.imgsz,
        device=args.device,
    )
    run_loop(
        sentinel,
        camera_index=args.camera,
        mirror=not args.no_mirror,
        show_fps=args.fps,
        infer_every_n=max(1, args.infer_every),
        alert_streak=max(1, args.alert_streak),
        enable_finger_paint=not args.no_finger_paint,
        openai_key=args.openai_key,
        openai_model=args.openai_model,
    )


if __name__ == "__main__":
    main()
