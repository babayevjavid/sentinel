/**
 * Local browser-side scene description.
 * Analyses brightness, color mood, and object positions to produce a
 * human-readable multi-line text — no server required.
 */

const _sc  = new OffscreenCanvas(64, 64);
const _sctx = _sc.getContext("2d");

export function describeScene(video, objects, color) {
  const w = video.videoWidth  || 640;
  const h = video.videoHeight || 480;

  // ── Brightness + warm/cool tone ──────────────────────────────────────────
  _sctx.drawImage(video, 0, 0, 64, 64);
  const px = _sctx.getImageData(0, 0, 64, 64).data;
  let brightness = 0, warmth = 0;
  for (let i = 0; i < px.length; i += 4) {
    brightness += 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
    warmth     += px[i] - px[i + 2]; // R-B difference
  }
  const n = px.length / 4;
  brightness /= n;
  warmth     /= n;

  const lightLevel = brightness > 165 ? "brightly lit"
                   : brightness > 100 ? "well-lit"
                   : brightness > 55  ? "dimly lit"
                   : "very dark";

  const tone = warmth > 18  ? "warm tones"
             : warmth < -18 ? "cool tones"
             : "neutral tones";

  // ── Place heuristic ───────────────────────────────────────────────────────
  const place = brightness > 145
    ? "The space appears well-lit — could be indoors near a window or outdoors."
    : brightness < 45
    ? "The scene is quite dark — possibly indoors at night or low lighting."
    : "A moderately lit environment.";

  // ── Object positions ──────────────────────────────────────────────────────
  const quad = (obj) => {
    const cx = (obj.x1 + obj.x2) / 2;
    const cy = (obj.y1 + obj.y2) / 2;
    const col = cx < w / 3 ? "left"   : cx > 2 * w / 3 ? "right"  : "center";
    const row = cy < h / 3 ? "upper"  : cy > 2 * h / 3 ? "lower"  : "middle";
    return `${row}-${col}`;
  };

  // ── Build text ────────────────────────────────────────────────────────────
  const lines = [
    `Lighting:  ${lightLevel}, ${tone}.`,
    `Setting:   ${place}`,
  ];

  if (color && color !== "—") {
    lines.push(`Center color: ${color}.`);
  }

  if (objects.length === 0) {
    lines.push("No objects detected in the scene.");
  } else {
    lines.push(`\nDetected ${objects.length} object${objects.length > 1 ? "s" : ""}:`);
    for (const o of objects.slice(0, 8)) {
      const pct = Math.round(o.confidence * 100);
      lines.push(`  · ${o.name} (${pct}%)  —  ${quad(o)}`);
    }
  }

  return lines.join("\n");
}
