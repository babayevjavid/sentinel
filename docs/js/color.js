/**
 * Samples the center 50×50 patch of a video frame and returns a color name.
 * Uses median RGB → HSV → named color string.
 */

const _oc  = new OffscreenCanvas(50, 50);
const _ctx = _oc.getContext("2d");

export function getColor(video) {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (!vw || !vh) return "—";

  const cx = Math.floor(vw / 2);
  const cy = Math.floor(vh / 2);
  _ctx.drawImage(video, cx - 25, cy - 25, 50, 50, 0, 0, 50, 50);
  const px = _ctx.getImageData(0, 0, 50, 50).data;

  const rs = [], gs = [], bs = [];
  for (let i = 0; i < px.length; i += 4) {
    rs.push(px[i]);
    gs.push(px[i + 1]);
    bs.push(px[i + 2]);
  }

  const med = arr => {
    const s = [...arr].sort((a, b) => a - b);
    return s[s.length >> 1];
  };

  return _name(med(rs), med(gs), med(bs));
}

function _name(r, g, b) {
  const rf = r / 255, gf = g / 255, bf = b / 255;
  const max = Math.max(rf, gf, bf);
  const min = Math.min(rf, gf, bf);
  const d   = max - min;
  const v   = max;
  const s   = max === 0 ? 0 : d / max;

  if (v < 0.12)              return "black";
  if (v > 0.88 && s < 0.10) return "white";
  if (s < 0.12) {
    if (v < 0.35) return "dark gray";
    if (v > 0.65) return "light gray";
    return "gray";
  }

  let h = 0;
  if (d > 0) {
    if (max === rf)       h = ((gf - bf) / d) % 6;
    else if (max === gf)  h = (bf - rf) / d + 2;
    else                  h = (rf - gf) / d + 4;
    h = (h * 60 + 360) % 360;
  }

  if (h < 15  || h >= 345) return s > 0.5 ? "red"       : "pink";
  if (h < 45)              return s > 0.5 ? "orange"    : "peach";
  if (h < 65)              return s > 0.5 ? "yellow"    : "pale yellow";
  if (h < 150)             return s > 0.4 ? "green"     : "olive";
  if (h < 195)             return s > 0.4 ? "cyan"      : "teal";
  if (h < 255)             return s > 0.4 ? "blue"      : "steel blue";
  if (h < 285)             return s > 0.4 ? "purple"    : "lavender";
  return                          s > 0.5 ? "magenta"   : "mauve";
}
