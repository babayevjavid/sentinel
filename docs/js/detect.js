/**
 * Object detection using TF.js COCO-SSD — runs entirely in the browser.
 *
 * Results use the same shape as the Python backend:
 *   { name, confidence, area_ratio, x1, y1, x2, y2 }
 *
 * DANGER_CLASSES are flagged as "hits" when their bounding box covers
 * more than PROXIMITY_RATIO of the total frame area.
 */

const DANGER_CLASSES = new Set([
  "person", "car", "truck", "bus", "motorcycle", "bicycle",
]);

const PROXIMITY_RATIO = 0.12; // bbox > 12% of frame = nearby

export class Detector {
  constructor() {
    this._model = null;
    this._ready = false;
    this._running = false;
  }

  async init(onProgress) {
    if (!window.cocoSsd) {
      throw new Error("COCO-SSD not loaded — check internet connection.");
    }
    onProgress?.("Loading detection model (~7 MB, first visit only)…");
    this._model = await window.cocoSsd.load({ base: "mobilenet_v2" });
    this._ready = true;
    onProgress?.("Detection model ready.");
  }

  /**
   * Detect objects in the current video frame.
   * Returns { hits: [...danger objs], objects: [...all objs] }
   * Non-blocking: returns empty arrays while a previous call is still running.
   */
  async detect(videoEl) {
    if (!this._ready || !videoEl.videoWidth || this._running) {
      return { hits: [], objects: [] };
    }

    this._running = true;
    try {
      const preds = await this._model.detect(videoEl);
      const area  = videoEl.videoWidth * videoEl.videoHeight;

      const objects = preds.map(p => ({
        name:       p.class,
        confidence: p.score,
        area_ratio: (p.bbox[2] * p.bbox[3]) / area,
        x1: p.bbox[0],
        y1: p.bbox[1],
        x2: p.bbox[0] + p.bbox[2],
        y2: p.bbox[1] + p.bbox[3],
      }));

      const hits = objects.filter(o =>
        DANGER_CLASSES.has(o.name) && o.area_ratio >= PROXIMITY_RATIO
      );

      return { hits, objects };
    } finally {
      this._running = false;
    }
  }
}
