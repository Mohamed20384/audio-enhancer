"""Synchronized A/B timeline player (a Streamlit HTML component).

Two waveform lanes (original / enhanced) share one transport. Switching between
them keeps the playhead position, so the comparison is instantaneous. The
"Match loudness" switch attenuates whichever version is louder so the two play
at the same integrated loudness, which keeps a volume difference from passing
for a quality difference.

Keys: Space play/pause, A original, B enhanced, Left/Right seek 5 s.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import streamlit.components.v1 as components

from enhancer import dsp


def waveform_peaks(audio: np.ndarray, buckets: int = 1600) -> list:
    mono = dsp.to_mono(dsp.as_2d(audio)).astype(np.float32)
    if len(mono) < buckets:
        buckets = max(1, len(mono))
    edges = np.linspace(0, len(mono), buckets + 1).astype(int)[:-1]
    mx = np.maximum.reduceat(mono, edges)
    mn = np.minimum.reduceat(mono, edges)
    return np.round(np.stack([mn, mx], axis=1), 4).tolist()


def _data_uri(path: Path) -> str:
    return "data:audio/mpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode()


_TEMPLATE = r"""
<!doctype html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Onest:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{--stage:#17181B;--panel:#202226;--raised:#2A2D33;--line:#363940;--text:#E8EAED;--muted:#9AA0A8;
      --accent:#1FD1C7;--orig:#8B93A1}
*{box-sizing:border-box}
body{margin:0;background:transparent;color:var(--text);font-family:Onest,"Segoe UI",system-ui,sans-serif;
     font-variant-numeric:tabular-nums}
.wrap{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px 10px}
.bar{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:10px}
button{font:inherit;color:var(--text);background:var(--raised);border:1px solid var(--line);border-radius:7px;
       padding:6px 12px;cursor:pointer}
button:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
button:disabled{opacity:.45;cursor:not-allowed}
#play{min-width:76px;font-weight:600}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:7px;overflow:hidden}
.seg button{border:0;border-radius:0;background:transparent;padding:6px 14px;color:var(--muted)}
.seg button.on[data-k="a"]{background:#343840;color:var(--text)}
.seg button.on[data-k="b"]{background:rgba(31,209,199,.16);color:var(--accent)}
#time{color:var(--muted);min-width:120px}
label{color:var(--muted);display:flex;align-items:center;gap:6px;cursor:pointer;user-select:none}
.hint{color:var(--muted);font-size:.82rem;flex-basis:100%;margin-top:-2px}
html,body{overflow:hidden}
canvas{width:100%;height:__CANVAS_H__px;display:block;cursor:pointer;border-radius:6px;background:var(--stage)}
</style></head><body>
<div class="wrap">
  <div class="bar">
    <button id="play" aria-label="Play or pause">Play</button>
    <span id="time">0:00.0 / 0:00.0</span>
    <div class="seg" role="group" aria-label="Version">
      <button data-k="a" class="on" aria-pressed="true">Original</button>
      <button data-k="b" aria-pressed="false" __B_DISABLED__>Enhanced</button>
    </div>
    <label title="Play both versions at the same integrated loudness"><input type="checkbox" id="match" checked __B_DISABLED__>Match loudness</label>
    <span class="hint">__HINT__</span>
  </div>
  <canvas id="wave" aria-label="Waveforms. Click to seek."></canvas>
</div>
<script>
const D = __DATA__;
const A = new Audio(D.srcA); A.preload = "auto";
const B = D.srcB ? new Audio(D.srcB) : null; if (B) B.preload = "auto";
let active = A, matched = !!B;
const playBtn = document.getElementById("play"), timeEl = document.getElementById("time");
const cv = document.getElementById("wave"), ctx = cv.getContext("2d");
const segBtns = [...document.querySelectorAll(".seg button")];
const fmt = t => { t = Math.max(0, t || 0); const m = Math.floor(t / 60); return m + ":" + (t - 60 * m).toFixed(1).padStart(4, "0"); };
function gains() {
  if (!B || !matched) return [1, 1];
  const d = D.lufsB - D.lufsA;              // >0: enhanced louder
  return [Math.min(1, Math.pow(10, d / 20)), Math.min(1, Math.pow(10, -d / 20))];
}
function applyVol() { const [ga, gb] = gains(); A.volume = ga; if (B) B.volume = gb; }
function setActive(k) {
  const to = k === "b" && B ? B : A;
  if (to !== active) {
    const t = active.currentTime, playing = !active.paused;
    active.pause(); to.currentTime = t; active = to;
    if (playing) to.play();
  }
  segBtns.forEach(b => { const on = (b.dataset.k === "b") === (active === B); b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); });
  draw();
}
function togglePlay() { if (active.paused) active.play(); else active.pause(); }
function seek(t) { t = Math.min(Math.max(0, t), D.duration); A.currentTime = t; if (B) B.currentTime = t; draw(); }
playBtn.onclick = togglePlay;
segBtns.forEach(b => b.onclick = () => setActive(b.dataset.k));
document.getElementById("match").onchange = e => { matched = e.target.checked; applyVol(); draw(); };
[A, B].forEach(el => { if (!el) return;
  el.addEventListener("play", () => { playBtn.textContent = "Pause"; loop(); });
  el.addEventListener("pause", () => { playBtn.textContent = "Play"; draw(); });
  el.addEventListener("ended", () => { playBtn.textContent = "Play"; draw(); }); });
document.addEventListener("keydown", e => {
  if (e.code === "Space") { e.preventDefault(); togglePlay(); }
  else if (e.key === "a" || e.key === "A") setActive("a");
  else if ((e.key === "b" || e.key === "B") && B) setActive("b");
  else if (e.key === "ArrowLeft") seek(active.currentTime - 5);
  else if (e.key === "ArrowRight") seek(active.currentTime + 5);
});
cv.addEventListener("click", e => { const r = cv.getBoundingClientRect(); seek((e.clientX - r.left) / r.width * D.duration); });
function lane(peaks, y0, h, scale, color, dim, progressX) {
  const W = cv.width, n = peaks.length, mid = y0 + h / 2;
  for (let x = 0; x < W; x++) {
    const p = peaks[Math.min(n - 1, Math.floor(x / W * n))];
    const top = mid - p[1] * scale * (h / 2), bot = mid - p[0] * scale * (h / 2);
    ctx.fillStyle = x <= progressX ? color : dim;
    ctx.fillRect(x, top, 1, Math.max(1, bot - top));
  }
}
function draw() {
  const dpr = window.devicePixelRatio || 1;
  const W = Math.floor(cv.clientWidth * dpr), H = Math.floor(cv.clientHeight * dpr);
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  ctx.clearRect(0, 0, W, H);
  const [ga, gb] = gains();
  const peakA = D.maxA * ga, peakB = B ? D.maxB * gb : 0;
  const scale = 0.92 / Math.max(peakA, peakB, 1e-6);
  const t = active.currentTime, px = t / D.duration * W;
  const lanes = B ? 2 : 1, gap = 10 * dpr, lh = (H - gap * (lanes - 1)) / lanes;
  const aOn = active === A;
  lane(D.peaksA, 0, lh, scale * ga, aOn ? "#C3C9D2" : "#5E6470", aOn ? "#6E7582" : "#3E424A", px);
  ctx.font = (12 * dpr) + "px Onest, Segoe UI, sans-serif"; ctx.fillStyle = aOn ? "#E8EAED" : "#7D838D";
  ctx.fillText("Original", 8 * dpr, 16 * dpr);
  if (B) {
    lane(D.peaksB, lh + gap, lh, scale * gb, aOn ? "#2E8C87" : "#1FD1C7", aOn ? "#24504E" : "#1A7570", px);
    ctx.fillStyle = aOn ? "#7D838D" : "#1FD1C7";
    ctx.fillText("Enhanced", 8 * dpr, lh + gap + 16 * dpr);
  }
  ctx.fillStyle = "#E8EAED"; ctx.fillRect(Math.round(px), 0, Math.max(1, dpr), H);
  timeEl.textContent = fmt(t) + " / " + fmt(D.duration);
}
function loop() { draw(); if (!active.paused) requestAnimationFrame(loop); }
// size the (same-origin srcdoc) iframe to its content so wrapped controls never crop the canvas
function fit() { try { const f = window.frameElement; if (f) f.style.height = Math.ceil(document.querySelector(".wrap").getBoundingClientRect().height + 2) + "px"; } catch (e) {} }
new ResizeObserver(() => { fit(); draw(); }).observe(document.querySelector(".wrap"));
window.addEventListener("resize", draw);
applyVol(); draw(); fit();
</script></body></html>
"""


def ab_player(original_mp3: Path, original_peaks: list, original_lufs: float, duration: float,
              enhanced_mp3: Path | None = None, enhanced_peaks: list | None = None,
              enhanced_lufs: float | None = None, canvas_height: int = 170, key: str = "ab") -> None:
    has_b = enhanced_mp3 is not None and enhanced_peaks is not None
    data = {
        "srcA": _data_uri(original_mp3), "srcB": _data_uri(enhanced_mp3) if has_b else None,
        "peaksA": original_peaks, "peaksB": enhanced_peaks if has_b else None,
        "maxA": float(np.max(np.abs(original_peaks))) if original_peaks else 1.0,
        "maxB": float(np.max(np.abs(enhanced_peaks))) if has_b else 1.0,
        "lufsA": original_lufs if np.isfinite(original_lufs) else -30.0,
        "lufsB": enhanced_lufs if has_b and enhanced_lufs is not None and np.isfinite(enhanced_lufs) else -30.0,
        "duration": float(duration),
    }
    hint = ("Space plays, A and B switch versions, click the waveform to seek" if has_b
            else "Enhance the audio to compare versions")
    html = (_TEMPLATE.replace("__DATA__", json.dumps(data))
            .replace("__CANVAS_H__", str(canvas_height if has_b else canvas_height // 2 + 20))
            .replace("__B_DISABLED__", "" if has_b else "disabled")
            .replace("__HINT__", hint))
    components.html(html, height=(canvas_height if has_b else canvas_height // 2 + 20) + 112)
