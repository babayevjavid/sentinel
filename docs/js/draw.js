/**
 * FingerPaint — browser-side finger drawing using MediaPipe Hand Landmarker.
 *
 * Gestures (detected from raw, un-mirrored landmarks):
 *   Index only extended          → DRAW (orange stroke)
 *   Index + middle both extended → ERASE (clear alpha)
 *   Anything else                → IDLE (move without drawing)
 *
 * The overlay canvas has no CSS mirror transform; we flip x in JS so
 * everything aligns with the CSS-mirrored <video> element.
 */

const MEDIAPIPE_CDN  = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const MODEL_URL      = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const DRAW_COLOR     = "#ff8800";
const SMOOTH_ALPHA   = 0.35;

export class FingerPaint {
  constructor() {
    this._landmarker  = null;
    this._ready       = false;
    this._ink         = null;   // OffscreenCanvas for persistent strokes
    this._inkCtx      = null;
    this._prevDraw    = null;
    this._prevErase   = null;
    this._smooth      = [0, 0];
    this._videoMs     = 0;

    /** Adjustable by app.js via finger.drawWidth / finger.eraseWidth */
    this.drawWidth    = 5;
    this.eraseWidth   = 33;
  }

  // ── Initialise MediaPipe (async, call once) ──────────────────────────────
  async init() {
    try {
      const { FilesetResolver, HandLandmarker } = await import(
        `${MEDIAPIPE_CDN}/vision_bundle.mjs`
      );
      const vision = await FilesetResolver.forVisionTasks(`${MEDIAPIPE_CDN}/wasm`);
      this._landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: MODEL_URL,
        },
        runningMode: "VIDEO",
        numHands: 1,
        minHandDetectionConfidence: 0.6,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence:     0.5,
      });
      this._ready = true;
      console.log("[FingerPaint] Hand landmarker ready.");
    } catch (err) {
      console.warn("[FingerPaint] MediaPipe failed to load:", err);
      this._ready = false;
    }
  }

  // ── Resize / create ink canvas ───────────────────────────────────────────
  resize(w, h) {
    if (!this._ink) {
      this._ink    = new OffscreenCanvas(w, h);
      this._inkCtx = this._ink.getContext("2d", { alpha: true });
      return;
    }
    if (this._ink.width === w && this._ink.height === h) return;
    // Stretch existing strokes to new size
    const tmp = new OffscreenCanvas(w, h);
    tmp.getContext("2d").drawImage(this._ink, 0, 0, w, h);
    this._ink    = tmp;
    this._inkCtx = this._ink.getContext("2d", { alpha: true });
  }

  // ── Clear all strokes ────────────────────────────────────────────────────
  clearCanvas() {
    if (this._inkCtx) {
      this._inkCtx.clearRect(0, 0, this._ink.width, this._ink.height);
    }
    this._prevDraw  = null;
    this._prevErase = null;
  }

  /**
   * Process one video frame: detect hand, update ink, composite onto ctx.
   * Synchronous after init — safe to call inside requestAnimationFrame.
   * @param {HTMLVideoElement} video
   * @param {CanvasRenderingContext2D} ctx  overlay canvas context
   * @param {number} timestamp              from requestAnimationFrame (ms)
   */
  processFrame(video, ctx, timestamp = performance.now()) {
    const w = ctx.canvas.width;
    const h = ctx.canvas.height;

    if (!this._ink || this._ink.width !== w || this._ink.height !== h) {
      this.resize(w, h);
    }

    // ── Hand detection ────────────────────────────────────────────────────
    let gesture = "none";
    let sx = 0, sy = 0;
    let hasHand = false;

    if (this._ready && this._landmarker && video.videoWidth) {
      this._videoMs += 33;
      const result = this._landmarker.detectForVideo(video, this._videoMs);

      if (result.landmarks?.length) {
        hasHand = true;
        const lm      = result.landmarks[0];
        gesture       = this._classify(lm);
        const [tx, ty] = this._indexTip(lm, w, h);

        // Exponential smoothing
        this._smooth[0] += SMOOTH_ALPHA * (tx - this._smooth[0]);
        this._smooth[1] += SMOOTH_ALPHA * (ty - this._smooth[1]);
        sx = Math.round(Math.max(0, Math.min(w - 1, this._smooth[0])));
        sy = Math.round(Math.max(0, Math.min(h - 1, this._smooth[1])));

        this._updateInk(gesture, sx, sy);
      } else {
        this._prevDraw  = null;
        this._prevErase = null;
      }
    }

    // ── Composite ink ─────────────────────────────────────────────────────
    this.compositeOnto(ctx);

    // ── Cursor / hint ─────────────────────────────────────────────────────
    if (!this._ready) {
      this._hint(ctx, "Loading hand model from server…", w, h);
    } else if (!hasHand) {
      this._hint(ctx, "Raise index finger to draw  ·  Index+middle to erase", w, h);
    } else {
      this._drawCursor(ctx, sx, sy, gesture);
    }
  }

  // ── Composite ink canvas onto target ctx ─────────────────────────────────
  compositeOnto(ctx) {
    if (!this._ink) return;
    ctx.drawImage(this._ink, 0, 0);
  }

  // ── Private helpers ───────────────────────────────────────────────────────

  _updateInk(gesture, sx, sy) {
    if (gesture === "draw") {
      this._prevErase = null;
      if (this._prevDraw) {
        this._inkCtx.beginPath();
        this._inkCtx.moveTo(...this._prevDraw);
        this._inkCtx.lineTo(sx, sy);
        this._inkCtx.strokeStyle = DRAW_COLOR;
        this._inkCtx.lineWidth   = this.drawWidth;
        this._inkCtx.lineCap     = "round";
        this._inkCtx.lineJoin    = "round";
        this._inkCtx.stroke();
      }
      this._prevDraw = [sx, sy];

    } else if (gesture === "erase") {
      this._prevDraw = null;
      if (this._prevErase) {
        this._inkCtx.save();
        this._inkCtx.globalCompositeOperation = "destination-out";
        this._inkCtx.beginPath();
        this._inkCtx.moveTo(...this._prevErase);
        this._inkCtx.lineTo(sx, sy);
        this._inkCtx.lineWidth = this.eraseWidth;
        this._inkCtx.lineCap   = "round";
        this._inkCtx.stroke();
        this._inkCtx.restore();
      }
      this._prevErase = [sx, sy];

    } else {
      this._prevDraw  = null;
      this._prevErase = null;
    }
  }

  /** Index only → draw; index + middle → erase; else → none. */
  _classify(lm) {
    const up = (tip, pip) => lm[tip].y + 0.025 < lm[pip].y;
    const idx  = up(8,  6);
    const mid  = up(12, 10);
    const ring = up(16, 14);
    const pnk  = up(20, 18);
    if (idx && mid && !ring && !pnk) return "erase";
    if (idx && !mid)                 return "draw";
    return "none";
  }

  /**
   * Return index-finger tip in canvas coordinates.
   * x is flipped to match the CSS-mirrored video.
   */
  _indexTip(lm, w, h) {
    return [(1 - lm[8].x) * w, lm[8].y * h];
  }

  _drawCursor(ctx, sx, sy, gesture) {
    const color = gesture === "draw"  ? DRAW_COLOR
                : gesture === "erase" ? "#ff4545"
                : "rgba(255,255,255,0.55)";
    const radius = gesture === "erase" ? this.eraseWidth / 2
                 : gesture === "draw"  ? Math.max(4, this.drawWidth / 2)
                 : 5;

    ctx.save();
    ctx.beginPath();
    ctx.arc(sx, sy, radius, 0, Math.PI * 2);
    ctx.strokeStyle = color;
    ctx.lineWidth   = 2;
    ctx.stroke();
    if (gesture === "draw") {
      ctx.fillStyle = DRAW_COLOR + "33";
      ctx.fill();
    }
    ctx.restore();

    // Gesture label
    if (gesture !== "none") {
      ctx.save();
      ctx.font      = "10px 'JetBrains Mono', monospace";
      ctx.fillStyle = color;
      ctx.fillText(gesture.toUpperCase(), sx + radius + 6, sy - 4);
      ctx.restore();
    }
  }

  _hint(ctx, text, w, h) {
    ctx.save();
    ctx.font      = "11px 'JetBrains Mono', monospace";
    ctx.fillStyle = "rgba(251,191,36,0.6)";
    ctx.fillText(text, 12, h - 14);
    ctx.restore();
  }
}
