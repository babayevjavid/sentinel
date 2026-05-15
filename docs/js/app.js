/**
 * Project Sentinel — GitHub Pages (browser-only) version.
 *
 * All processing runs in the browser:
 *   · TF.js COCO-SSD  → object detection
 *   · Canvas sampling → color detection
 *   · Local heuristics → scene description
 *   · MediaPipe JS    → finger paint
 *   · Web Speech API  → voice alerts
 *
 * Keys: 1/2/3 modes | V describe now | X clear | D toggle voice | S stop voice
 */

import { FingerPaint }   from "./draw.js";
import { Detector }      from "./detect.js";
import { getColor }      from "./color.js";
import { describeScene } from "./describe.js";

// ── DOM refs ──────────────────────────────────────────────────────────────────
const video          = document.getElementById("video");
const overlay        = document.getElementById("overlay");
const ctx            = overlay.getContext("2d");
const appEl          = document.getElementById("app");
const loadingEl      = document.getElementById("loading");
const loadingMsg     = document.getElementById("loading-msg");
const modeBadge      = document.getElementById("mode-badge");
const colorSwatch    = document.getElementById("color-swatch");
const colorLabel     = document.getElementById("color-label");
const alertBar       = document.getElementById("alert-bar");
const descPanel      = document.getElementById("desc-panel");
const descText       = document.getElementById("desc-text");
const descClose      = document.getElementById("desc-close");
const actionBtn      = document.getElementById("action-btn");
const actionLbl      = document.getElementById("action-lbl");
const clearBtn       = document.getElementById("clear-btn");
const voiceBtn       = document.getElementById("voice-btn");
const voiceLbl       = document.getElementById("voice-lbl");
const stopBtn        = document.getElementById("stop-btn");
const modeBtns       = document.querySelectorAll(".mode-btn");
const thicknessBar   = document.getElementById("thickness-bar");
const thicknessTrack = document.getElementById("thickness-track");
const thicknessThumb = document.getElementById("thickness-thumb");
const thickPreview   = document.getElementById("thickness-preview");
const thickLabel     = document.getElementById("thickness-label");

// ── State ─────────────────────────────────────────────────────────────────────
let mode       = "sentinel";
let voiceOn    = true;
let alertTimer = null;
const speakTs  = {};
let lastObjects = [];
let lastColor   = "—";

const detector = new Detector();
const finger   = new FingerPaint();

// ── Camera ────────────────────────────────────────────────────────────────────
async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
    audio: false,
  });
  video.srcObject = stream;
  await new Promise(res => { video.onloadedmetadata = res; });
  await video.play();
  syncCanvasSize();
}

function syncCanvasSize() {
  if (!video.videoWidth) return;
  overlay.width  = video.videoWidth;
  overlay.height = video.videoHeight;
  finger.resize(overlay.width, overlay.height);
}
window.addEventListener("resize", syncCanvasSize);

// ── Detection loop ────────────────────────────────────────────────────────────
const DETECT_MS = 180;
let lastDetectTs = 0;

function scheduleDetect(ts) {
  if (ts - lastDetectTs < DETECT_MS || mode === "draw") return;
  lastDetectTs = ts;

  detector.detect(video).then(({ hits, objects }) => {
    lastObjects = objects;
    lastColor   = getColor(video);
    updateColor(lastColor);

    ctx.clearRect(0, 0, overlay.width, overlay.height);
    drawReticle();

    if (mode === "sentinel" && hits.length) {
      for (const h of hits) drawBox(h, "#ff4545");
      triggerAlert(hits[0]);
    }
    if (mode === "describe" && objects.length) {
      for (const o of objects) drawBox(o, "#60a5fa");
    }
  });
}

// ── Canvas helpers ─────────────────────────────────────────────────────────────
function flipX(x) { return overlay.width - x; }

function scale(raw, isX) {
  return raw * (isX ? overlay.width  / (video.videoWidth  || 1)
                    : overlay.height / (video.videoHeight || 1));
}

function drawBox(obj, color) {
  const rx1 = scale(flipX(obj.x2), true);
  const ry1 = scale(obj.y1, false);
  const rw  = scale(obj.x2 - obj.x1, true);
  const rh  = scale(obj.y2 - obj.y1, false);

  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.strokeRect(rx1, ry1, rw, rh);

  const label = `${obj.name}  ${Math.round(obj.confidence * 100)}%`;
  ctx.font = "500 10.5px 'JetBrains Mono', monospace";
  const tw = ctx.measureText(label).width;
  ctx.fillStyle = color + "28";
  ctx.fillRect(rx1, ry1 - 17, tw + 8, 17);
  ctx.fillStyle = "#fff";
  ctx.fillText(label, rx1 + 4, ry1 - 5);
  ctx.restore();
}

function drawReticle() {
  const cx = overlay.width  / 2;
  const cy = overlay.height / 2;
  const arm = 10, gap = 20;
  ctx.save();
  ctx.strokeStyle = "rgba(255,255,255,0.55)";
  ctx.lineWidth = 1.5;
  [[-1,-1],[1,-1],[-1,1],[1,1]].forEach(([sx, sy]) => {
    const ox = cx + sx * gap, oy = cy + sy * gap;
    ctx.beginPath();
    ctx.moveTo(ox + sx * arm, oy);
    ctx.lineTo(ox, oy);
    ctx.lineTo(ox, oy + sy * arm);
    ctx.stroke();
  });
  ctx.restore();
}

function updateColor(name) {
  colorLabel.textContent = name;
  const c = name.split(" ")[0].toLowerCase();
  const map = {
    red:"#e04", orange:"#e83", yellow:"#dd2", green:"#2a5",
    cyan:"#0bd", blue:"#37e", purple:"#82e", magenta:"#d3d",
    pink:"#e6a", black:"#111", white:"#eee", gray:"#777",
    olive:"#776", teal:"#178", lavender:"#99c",
  };
  colorSwatch.style.background = map[c] || "#666";
}

// ── Alerts ────────────────────────────────────────────────────────────────────
const ALERT_COOLDOWN = 5000;

function triggerAlert(hit) {
  const now = Date.now(), key = hit.name;
  if (speakTs[key] && now - speakTs[key] < ALERT_COOLDOWN) return;
  speakTs[key] = now;

  const msg = hit.name === "car"         ? "Warning: vehicle approaching"
            : hit.name === "truck"       ? "Warning: truck nearby"
            : hit.name === "bus"         ? "Warning: bus nearby"
            : hit.name === "person"      ? "Warning: person nearby"
            : hit.name === "motorcycle"  ? "Warning: motorcycle nearby"
            : `Warning: ${hit.name}`;

  alertBar.textContent = msg;
  alertBar.classList.add("show");
  clearTimeout(alertTimer);
  alertTimer = setTimeout(() => alertBar.classList.remove("show"), 4000);
  if (voiceOn) speak(msg, key, ALERT_COOLDOWN);
}

// ── Speech ────────────────────────────────────────────────────────────────────
const _speakCd = {};
function speak(text, key, cdMs) {
  if (!window.speechSynthesis || !voiceOn) return;
  const now = Date.now();
  if (_speakCd[key] && now - _speakCd[key] < cdMs) return;
  _speakCd[key] = now;
  speechSynthesis.cancel();
  const utt = new SpeechSynthesisUtterance(text);
  utt.rate = 1.05;
  utt.onstart = () => stopBtn.classList.add("speaking");
  utt.onend   = () => stopBtn.classList.remove("speaking");
  speechSynthesis.speak(utt);
}
function stopVoice() {
  speechSynthesis?.cancel();
  stopBtn.classList.remove("speaking");
}

// ── Description ───────────────────────────────────────────────────────────────
function triggerDescribe() {
  const text = describeScene(video, lastObjects, lastColor);
  descText.textContent = text;
  descPanel.hidden = false;
  speak(text.slice(0, 500), "desc", 2000);
}
descClose.addEventListener("click", () => { descPanel.hidden = true; });

// ── Mode management ───────────────────────────────────────────────────────────
const MODE_LABELS   = { sentinel: "SENTINEL", draw: "DRAW", describe: "DESCRIBE" };
const ACTION_LABELS = { sentinel: "Describe now", draw: "— N/A —", describe: "Describe now" };

function setMode(next) {
  if (mode === "draw" && next !== "draw") {
    finger.clearCanvas();
    overlay.classList.remove("draw-mode");
    thicknessBar.hidden = true;
  }
  mode = next;
  modeBadge.textContent = MODE_LABELS[mode];
  modeBadge.dataset.mode = mode;
  actionLbl.textContent = ACTION_LABELS[mode];
  modeBtns.forEach(b => b.classList.toggle("active", b.dataset.mode === mode));
  descPanel.hidden = true;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (next === "draw") {
    overlay.classList.add("draw-mode");
    thicknessBar.hidden = false;
    updateThicknessUI();
  } else {
    drawReticle();
  }
}
modeBtns.forEach(b => b.addEventListener("click", () => setMode(b.dataset.mode)));

// ── Buttons ───────────────────────────────────────────────────────────────────
actionBtn.addEventListener("click", () => { if (mode !== "draw") triggerDescribe(); });
clearBtn.addEventListener("click",  () => {
  finger.clearCanvas();
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (mode !== "draw") drawReticle();
});
voiceBtn.addEventListener("click", () => {
  voiceOn = !voiceOn;
  voiceBtn.classList.toggle("active", voiceOn);
  voiceLbl.textContent = voiceOn ? "Voice on" : "Voice off";
  if (!voiceOn) stopVoice();
});
stopBtn.addEventListener("click", stopVoice);

// ── Keyboard ──────────────────────────────────────────────────────────────────
window.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  switch (e.key) {
    case "1": setMode("sentinel");  break;
    case "2": setMode("draw");      break;
    case "3": setMode("describe");  break;
    case "v": case "V": if (mode !== "draw") triggerDescribe(); break;
    case "x": case "X":
      finger.clearCanvas();
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      if (mode !== "draw") drawReticle();
      break;
    case "d": case "D": voiceBtn.click(); break;
    case "s": case "S": stopVoice();      break;
  }
});

// ── Thickness slider ──────────────────────────────────────────────────────────
const THICK_MIN = 2, THICK_MAX = 30;
let thickness = 5, dragging = false;

function updateThicknessUI() {
  const pct    = (thickness - THICK_MIN) / (THICK_MAX - THICK_MIN);
  const trackH = thicknessTrack.offsetHeight || 130;
  thicknessThumb.style.top = `${(1 - pct) * trackH}px`;
  const sz = Math.round(thickness * 1.4 + 4);
  thickPreview.style.width  = sz + "px";
  thickPreview.style.height = sz + "px";
  thickLabel.textContent    = thickness + "px";
}

function applyThicknessFromY(clientY) {
  const rect = thicknessTrack.getBoundingClientRect();
  const pct  = 1 - Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
  thickness  = Math.round(THICK_MIN + pct * (THICK_MAX - THICK_MIN));
  finger.drawWidth  = thickness;
  finger.eraseWidth = Math.round(thickness * 6.5);
  updateThicknessUI();
}

thicknessTrack.addEventListener("mousedown", e => { dragging = true; applyThicknessFromY(e.clientY); });
document.addEventListener("mousemove",  e => { if (dragging) applyThicknessFromY(e.clientY); });
document.addEventListener("mouseup",    () => { dragging = false; });
thicknessTrack.addEventListener("touchstart", e => { dragging = true; applyThicknessFromY(e.touches[0].clientY); }, { passive: true });
document.addEventListener("touchmove",  e => { if (dragging) applyThicknessFromY(e.touches[0].clientY); }, { passive: true });
document.addEventListener("touchend",   () => { dragging = false; });

// ── Main render loop ──────────────────────────────────────────────────────────
function loop(ts) {
  scheduleDetect(ts);

  if (mode === "draw" && video.videoWidth) {
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    finger.processFrame(video, ctx, ts);
  }

  requestAnimationFrame(loop);
}

// ── Boot ──────────────────────────────────────────────────────────────────────
(async function boot() {
  try {
    loadingMsg.textContent = "Starting camera…";
    await startCamera();

    loadingMsg.textContent = "Loading detection model…";
    await detector.init(msg => { loadingMsg.textContent = msg; });

    loadingMsg.textContent = "Initialising hand model…";
    await finger.init();

    finger.drawWidth  = thickness;
    finger.eraseWidth = Math.round(thickness * 6.5);

    loadingEl.remove();
    appEl.hidden = false;
    updateThicknessUI();
    drawReticle();

    requestAnimationFrame(loop);
  } catch (err) {
    loadingMsg.textContent = "Error: " + err.message;
    loadingMsg.style.color = "#ff6b6b";
    console.error("[Sentinel] boot error:", err);
  }
})();
