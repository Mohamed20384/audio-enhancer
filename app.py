"""Audio Enhancer: local AI Normalize Loudness / Enhance Voice / Reduce Noise.

Run:  .\\run_app.ps1     (or)   .\\.venv\\Scripts\\python.exe -m streamlit run app.py
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Audio Enhancer", layout="wide", initial_sidebar_state="collapsed")

from enhancer import dsp  # noqa: E402
from enhancer.audio_loader import load_audio, probe  # noqa: E402
from enhancer.config import AUDIO_EXTENSIONS, OUTPUTS_DIR, UPLOADS_DIR, VIDEO_EXTENSIONS  # noqa: E402
from enhancer.loudness_normalizer import integrated_loudness, true_peak_dbtp  # noqa: E402
from enhancer.model_store import device_summary  # noqa: E402
from enhancer.pipeline import Settings, preview_mp3, process  # noqa: E402
from enhancer.report import interpret, metric_table  # noqa: E402
from enhancer.video_processor import mux_enhanced_audio, output_container, verify_remux  # noqa: E402
from ui.player import ab_player, waveform_peaks  # noqa: E402

PERF_FILE = OUTPUTS_DIR / "_perf.json"
LAST_INPUT = OUTPUTS_DIR / "_last_input.txt"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Onest:wght@400;500;600;700&display=swap');
:root{--stage:#17181B;--panel:#202226;--raised:#2A2D33;--line:#363940;--text:#E8EAED;--muted:#9AA0A8;
      --accent:#1FD1C7;--orig:#8B93A1;--warn:#F2B34A}
html, body, .stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp textarea,
[data-testid="stMarkdownContainer"]{font-family:Onest,"Segoe UI",system-ui,sans-serif}
.stApp{background:var(--stage)}
#MainMenu, footer, .stDeployButton, [data-testid="stToolbar"]{display:none !important}
header[data-testid="stHeader"]{background:transparent;height:0}
.block-container{padding-top:1.1rem;padding-bottom:2rem;max-width:1480px}
.topbar{display:flex;align-items:baseline;gap:16px;flex-wrap:wrap;border-bottom:1px solid var(--line);
        padding-bottom:12px;margin-bottom:18px}
.topbar h1{font-size:1.3rem;font-weight:650;letter-spacing:-.01em;margin:0;padding:0;color:var(--text)}
.topbar .file{color:var(--text);font-size:.95rem}
.topbar .dev{color:var(--muted);font-size:.85rem;margin-left:auto}
h3.sec{font-size:1rem;font-weight:600;color:var(--text);margin:22px 0 8px}
.st-key-inspector{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px 18px 14px}
.st-key-inspector h2{font-size:1.05rem;font-weight:650;margin:0 0 4px;color:var(--text)}
.st-key-inspector [data-testid="stCaptionContainer"]{color:var(--muted)}
.tool{border-top:1px solid var(--line);margin:14px -18px 6px;padding:0}
.props{display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));gap:10px 18px;
       background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:12px}
.prop.wide{grid-column:span 2}
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"]{color:#0B2725;font-weight:600}
.stButton button[kind="primary"]:disabled{color:var(--muted)}
.prop .k{color:var(--muted);font-size:.78rem}
.prop .v{color:var(--text);font-size:1rem;font-variant-numeric:tabular-nums}
table.metrics{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:.92rem}
table.metrics th{color:var(--muted);font-weight:500;text-align:right;padding:6px 10px;border-bottom:1px solid var(--line)}
table.metrics td{padding:6px 10px;border-bottom:1px solid #2B2E34;text-align:right;color:var(--text)}
table.metrics td:first-child, table.metrics th:first-child{text-align:left}
table.metrics tr.group td{color:var(--muted);font-weight:600;text-align:left;padding-top:16px;border-bottom:1px solid var(--line)}
table.metrics td.better{color:var(--accent)}
table.metrics td.worse{color:var(--warn)}
table.metrics td.flat{color:var(--muted)}
.findings{margin:10px 0 0;padding-left:18px;color:var(--text);line-height:1.55}
.findings li{margin-bottom:6px}
.note{color:var(--muted);font-size:.86rem;line-height:1.5}
.warnline{color:var(--warn);font-size:.9rem}
</style>
"""

LEVEL_KEYS = {"integrated_lufs", "loudness_range_lu", "true_peak_dbtp", "sample_peak_dbfs", "rms_dbfs",
              "speech_level_dbfs", "noise_floor_dbfs"}
INTENSITY_WORDS = [(0, "original audio"), (25, "light"), (50, "moderate"), (75, "strong"), (100, "maximum")]
LUFS_PRESETS = {"Broadcast, EBU R128 (-23 LUFS)": -23.0, "Podcast (-16 LUFS)": -16.0,
                "YouTube, TikTok, Reels (-14 LUFS)": -14.0, "Custom": None}


# --------------------------------------------------------------------------- helpers
def perf() -> dict:
    try:
        return json.loads(PERF_FILE.read_text())
    except Exception:
        return {}


def save_perf(result) -> None:
    d = perf()
    dur = len(result.original) / result.original_sr
    t = result.timings
    if t.get("voice_enhancement_s") and result.settings.ai_restoration:
        if t["voice_enhancement_s"] > 0.5 * dur:  # runs that reused the cached restoration are fast; skip them
            d["sr_rtf"] = t["voice_enhancement_s"] / dur
    if t.get("noise_reduction_s") and t["noise_reduction_s"] > 0.05:
        d[f"nr_rtf_{result.settings.noise_model}"] = t["noise_reduction_s"] / dur
    try:
        PERF_FILE.write_text(json.dumps(d))
    except Exception:
        pass


def fmt_dur(s: float) -> str:
    m, sec = divmod(int(round(s)), 60)
    return f"{m}:{sec:02d}"


def estimate_seconds(duration: float, s: Settings, cached_sr: bool) -> float:
    p = perf()
    est = 2.0 + 0.08 * duration
    if s.reduce_noise and s.noise_strength > 0:
        est += duration * p.get(f"nr_rtf_{s.noise_model}", 0.05 if s.noise_model == "deepfilternet3" else 1.0)
    if s.enhance_voice and s.enhance_intensity > 0:
        est += duration * (0.1 if (not s.ai_restoration or cached_sr) else p.get("sr_rtf", 3.6))
    return est


def human_seconds(s: float) -> str:
    if s < 60:
        return f"about {max(5, round(s / 5) * 5):.0f} s"
    return f"about {s / 60:.0f} min" if s >= 90 else "about 1 min"


def intensity_word(v: float) -> str:
    return min(INTENSITY_WORDS, key=lambda kv: abs(kv[0] - v))[1]


@st.cache_data(show_spinner=False, max_entries=8)
def describe_source(path: str, mtime: float) -> dict:
    """Probe + quick loudness of the source, plus a browser preview and waveform."""
    info = probe(path)
    audio, sr, info = load_audio(path, info)
    h = hashlib.sha1(f"{path}|{mtime}".encode()).hexdigest()[:12]
    prev = preview_mp3(audio, sr, OUTPUTS_DIR / "_previews" / h / "original.mp3")
    return {
        "info": info.to_dict(), "sr": sr, "duration": len(audio) / sr,
        "lufs": integrated_loudness(audio, sr), "tp": true_peak_dbtp(audio, sr),
        "preview": str(prev), "peaks": waveform_peaks(audio),
    }


def set_source(path: Path, label: str) -> None:
    if st.session_state.get("src_path") != str(path):
        st.session_state.src_path = str(path)
        st.session_state.src_label = label
        st.session_state.result = None
        st.session_state.result_settings = None
        st.session_state.cache = {}
        st.session_state.video_out = None
        try:
            LAST_INPUT.write_text(str(path), encoding="utf-8")
        except Exception:
            pass


def save_upload(up) -> Path:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    data = up.getvalue()
    digest = hashlib.sha1(data).hexdigest()[:10]
    target = UPLOADS_DIR / f"{Path(up.name).stem}_{digest}{Path(up.name).suffix.lower()}"
    if not target.exists():
        target.write_bytes(data)
    return target


def prop_grid(items: list[tuple[str, str]]) -> str:
    cells = "".join(f'<div class="prop{" wide" if len(v) > 12 else ""}"><div class="k">{k}</div>'
                    f'<div class="v">{v}</div></div>' for k, v in items)
    return f'<div class="props">{cells}</div>'


def metrics_html(rows: list[dict]) -> str:
    def fmt(v, dec):
        if v is None:
            return "n/a"
        return f"{v:,.0f}" if dec == 0 else f"{v:.{dec}f}"

    def cls(row):
        c, hb = row["change"], row["higher_is_better"]
        if c is None or hb is None:
            return "flat"
        if abs(c) < (0.05 if row["unit"] == "MOS" else 0.5):
            return "flat"
        return "better" if (c > 0) == hb else "worse"

    quality = [r for r in rows if r["key"] not in LEVEL_KEYS]
    level = [r for r in rows if r["key"] in LEVEL_KEYS]
    out = ['<table class="metrics"><thead><tr><th>Measurement</th><th>Original</th><th>Enhanced</th>'
           '<th>Change</th></tr></thead><tbody>']
    for title, group in (("Quality (independent of volume)", quality), ("Level", level)):
        out.append(f'<tr class="group"><td colspan="4">{title}</td></tr>')
        for r in group:
            u = f" {r['unit']}" if r["unit"] else ""
            ch = "" if r["change"] is None else f"{r['change']:+.{max(1, r['decimals']) if r['decimals'] else 0}f}"
            out.append(f"<tr><td>{r['metric']}</td><td>{fmt(r['original'], r['decimals'])}{u}</td>"
                       f"<td>{fmt(r['enhanced'], r['decimals'])}{u}</td><td class='{cls(r)}'>{ch}</td></tr>")
    out.append("</tbody></table>")
    return "".join(out)


# --------------------------------------------------------------------------- page
st.markdown(CSS, unsafe_allow_html=True)
for k, v in (("src_path", None), ("result", None), ("result_settings", None), ("cache", {}), ("video_out", None)):
    st.session_state.setdefault(k, v)

src = None
file_label = st.session_state.get("src_label") or "No file loaded"
st.markdown(
    f'<div class="topbar"><h1>Audio Enhancer</h1><span class="file">{file_label}</span>'
    f'<span class="dev">Runs locally on {device_summary()}</span></div>', unsafe_allow_html=True)

main, side = st.columns([2.35, 1], gap="large")

# --------------------------------------------------------------------------- source + player
with main:
    if not st.session_state.src_path:
        st.markdown('<h3 class="sec">Open a recording</h3>', unsafe_allow_html=True)
    tab_up, tab_path = st.tabs(["Upload a file", "Use a file on this PC"])
    with tab_up:
        up = st.file_uploader("Audio or video file", type=AUDIO_EXTENSIONS + VIDEO_EXTENSIONS,
                              label_visibility="collapsed")
        if up is not None and st.session_state.get("upload_id") != up.file_id:
            st.session_state.upload_id = up.file_id
            set_source(save_upload(up), up.name)
            st.rerun()
        st.caption("Audio or video. The original file is never modified.")
    with tab_path:
        default = LAST_INPUT.read_text(encoding="utf-8-sig").strip() if LAST_INPUT.exists() else ""
        c1, c2 = st.columns([5, 1])
        path_in = c1.text_input("File path", value=default, label_visibility="collapsed",
                                placeholder=r"C:\Videos\my recording.mp4")
        if c2.button("Open file", use_container_width=True):
            pth = Path(path_in.strip().strip('"'))
            if pth.is_file():
                set_source(pth, pth.name)
                st.rerun()
            else:
                st.error("No file at that path.")
        st.caption("Large videos open faster this way because nothing is copied.")

    if st.session_state.src_path and Path(st.session_state.src_path).is_file():
        p = Path(st.session_state.src_path)
        with st.spinner("Reading the file..."):
            try:
                src = describe_source(str(p), p.stat().st_mtime)
            except Exception as exc:
                st.error(f"Could not read this file: {exc}")
                src = None

    if src:
        info = src["info"]
        items = [("Duration", fmt_dur(src["duration"])), ("Sample rate", f"{info['sample_rate']} Hz"),
                 ("Channels", str(info["channels"])), ("Codec", info["audio_codec"] or "n/a"),
                 ("Loudness", f"{src['lufs']:.1f} LUFS"), ("True peak", f"{src['tp']:.1f} dBTP")]
        if info["audio_bitrate_kbps"]:
            items.insert(4, ("Bitrate", f"{info['audio_bitrate_kbps']:.0f} kb/s"))
        if info["has_video"]:
            items.append(("Video", f"{info['width']}x{info['height']}, {info['fps']:.0f} fps"))
        st.markdown(prop_grid(items), unsafe_allow_html=True)

        res = st.session_state.result
        if res is not None and "preview_enhanced" in res.files:
            ab_player(Path(src["preview"]), src["peaks"], src["lufs"], src["duration"],
                      res.files["preview_enhanced"], waveform_peaks(res.enhanced),
                      res.metrics["enhanced"]["integrated_lufs"])
        else:
            ab_player(Path(src["preview"]), src["peaks"], src["lufs"], src["duration"])

# --------------------------------------------------------------------------- inspector
with side:
    with st.container(key="inspector"):
        st.markdown("<h2>Adjust</h2>", unsafe_allow_html=True)

        normalize = st.toggle("Normalize loudness", value=True)
        preset = st.selectbox("Loudness target", list(LUFS_PRESETS), index=0, disabled=not normalize,
                              label_visibility="collapsed")
        if LUFS_PRESETS[preset] is None:
            target = st.slider("Target (LUFS)", -30.0, -9.0, -23.0, 0.5, disabled=not normalize)
        else:
            target = LUFS_PRESETS[preset]
        st.caption(f"Integrated loudness {target:.1f} LUFS, true peak limited to -1 dBTP.")

        st.markdown('<div class="tool"></div>', unsafe_allow_html=True)
        enhance = st.toggle("Enhance voice", value=True)
        intensity = st.slider("Intensity", 0, 100, 50, 5, disabled=not enhance, format="%d%%")
        ai_rest = st.checkbox("AI restoration (MossFormer2 SR)", value=True, disabled=not enhance,
                              help="Regenerates the dull or missing high band of the voice with a pretrained "
                                   "speech super-resolution model. Slow on CPU; the result is cached, so "
                                   "changing only the intensity afterwards is fast.")
        st.caption(f"{intensity}% is {intensity_word(intensity)}. Adds clarity and presence, evens out the "
                   "tone and dynamics, and keeps the voice's character.")

        st.markdown('<div class="tool"></div>', unsafe_allow_html=True)
        denoise = st.toggle("Reduce noise", value=True)
        strength = st.slider("Strength", 0, 100, 70, 5, disabled=not denoise, format="%d%%")
        model_label = st.radio("Model", ["DeepFilterNet3 (fast, natural)", "MossFormer2 SE 48K (stronger, slower)"],
                               index=0, disabled=not denoise)
        noise_model = "deepfilternet3" if model_label.startswith("DeepFilterNet") else "mossformer2_se_48k"
        st.caption("Removes fans, traffic, keyboard and computer noise. Below 100% some natural room "
                   "tone is kept.")

        with st.expander("Advanced"):
            ceiling = st.slider("True-peak ceiling (dBTP)", -3.0, -0.1, -1.0, 0.1)
            chmode = st.selectbox("Channels", ["auto", "mono", "stereo"], index=0,
                                  help="Auto processes identical L/R once as mono. Stereo processes each channel.")
            dnsmos_on = st.checkbox("Score quality with DNSMOS", value=True)
            stages_on = st.checkbox("Save each stage as WAV", value=False)

        settings = Settings(normalize=normalize, target_lufs=float(target), true_peak_dbtp=float(ceiling),
                            reduce_noise=denoise, noise_strength=float(strength), noise_model=noise_model,
                            enhance_voice=enhance, enhance_intensity=float(intensity), ai_restoration=ai_rest,
                            channel_mode=chmode, export_mp3=True, export_video=False, save_stages=stages_on,
                            make_previews=True, analyze_dnsmos=dnsmos_on)

        st.markdown('<div class="tool"></div>', unsafe_allow_html=True)
        cached_sr = any(isinstance(k, tuple) and len(k) == 3 and k[1] == 0 for k in st.session_state.cache)
        if src:
            est = estimate_seconds(src["duration"], settings, cached_sr)
            st.caption(f"Estimated processing time: {human_seconds(est)}.")
        go = st.button("Enhance audio", type="primary", use_container_width=True, disabled=src is None)
        status = st.empty()

        if go and src:
            bar = status.progress(0.0, text="Starting")
            t0 = time.time()

            def on_progress(frac, msg):
                bar.progress(min(1.0, frac), text=f"{msg} ({time.time() - t0:.0f} s)")

            try:
                res = process(st.session_state.src_path, settings, progress=on_progress,
                              cache=st.session_state.cache)
                st.session_state.result = res
                st.session_state.result_settings = settings.to_dict()
                st.session_state.video_out = None
                save_perf(res)
                st.rerun()  # redraw the A/B player and measurements with the new result
            except Exception as exc:
                status.error(f"Processing failed: {exc}")
                st.exception(exc)

        res = st.session_state.result
        if res is not None:
            st.markdown('<div class="tool"></div>', unsafe_allow_html=True)
            st.markdown("<h2>Export</h2>", unsafe_allow_html=True)
            if st.session_state.result_settings != settings.to_dict():
                st.markdown('<p class="warnline">Settings changed since the last run. Enhance again to '
                            'apply them.</p>', unsafe_allow_html=True)
            wav = res.files["enhanced_wav"]
            st.download_button("Download WAV (24-bit, 48 kHz)", wav.read_bytes(), file_name=wav.name,
                               mime="audio/wav", use_container_width=True)
            if "enhanced_mp3" in res.files:
                mp3 = res.files["enhanced_mp3"]
                st.download_button("Download MP3 (320 kb/s)", mp3.read_bytes(), file_name=mp3.name,
                                   mime="audio/mpeg", use_container_width=True)
            if res.info.has_video:
                if st.session_state.video_out is None:
                    if st.button("Create enhanced video", use_container_width=True,
                                 help="Copies the video stream untouched and replaces only the audio."):
                        with st.spinner("Muxing video..."):
                            out = res.job_dir / f"{wav.stem}{output_container(res.input_path)}"
                            mux_enhanced_audio(res.input_path, wav, out, res.info)
                            st.session_state.video_out = {"path": str(out),
                                                          "check": verify_remux(res.input_path, out)}
                        st.rerun()
                else:
                    vo = Path(st.session_state.video_out["path"])
                    chk = st.session_state.video_out["check"]
                    st.download_button(f"Download video ({vo.suffix[1:].upper()})", vo.read_bytes(),
                                       file_name=vo.name, use_container_width=True)
                    st.caption("Video stream copied without re-encoding: "
                               f"{'verified identical' if chk['video_packets_identical'] else 'CHECK FAILED'}. "
                               f"Duration {chk['duration_output_s']:.2f} s.")
            if st.button("Show files in Explorer", use_container_width=True):
                os.startfile(res.job_dir)  # local app on Windows
            st.caption(f"Saved in {res.job_dir}")

# --------------------------------------------------------------------------- results
with main:
    if src:
        res = st.session_state.result
        if res is not None:
            rows = metric_table(res.metrics["original"], res.metrics["enhanced"])
            st.markdown('<h3 class="sec">What changed</h3>', unsafe_allow_html=True)
            findings = interpret(rows, res)
            st.markdown('<ul class="findings">' + "".join(f"<li>{f}</li>" for f in findings) + "</ul>",
                        unsafe_allow_html=True)
            warn = res.stages.get("loudness", {}).get("warning")
            if warn:
                st.markdown(f'<p class="warnline">{warn}</p>', unsafe_allow_html=True)
            st.markdown('<h3 class="sec">Measurements</h3>', unsafe_allow_html=True)
            st.markdown(metrics_html(rows), unsafe_allow_html=True)
            st.markdown('<p class="note">Teal and amber mark changes in the better or worse direction. '
                        'Level rows change with volume by design, so judge quality by the first group. '
                        'DNSMOS is scored on loudness-matched copies at 16 kHz, so it cannot see the band above '
                        '8 kHz. Trust your ears with Match loudness on.</p>', unsafe_allow_html=True)
            t = res.timings
            st.markdown(f'<p class="note">Processed in {t["processing_s"]:.1f} s '
                        f'({t["real_time_factor"]:.2f}x real time) on {res.device}. '
                        + " ".join(res.notes) + "</p>", unsafe_allow_html=True)
            with st.expander("Spectrograms, speech spectrum and EQ"):
                st.image(str(res.files["report_png"]), use_container_width=True)
            with st.expander("Processing details"):
                st.json({"stages": res.stages, "timings": res.timings}, expanded=False)
    else:
        st.markdown('<p class="note">Upload a recording or paste the path of a file on this PC. Video files '
                    'work too: the audio is enhanced and you can export a copy of the video with the new '
                    'sound.</p>', unsafe_allow_html=True)
