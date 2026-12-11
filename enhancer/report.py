"""Before/after comparison report (JSON + Markdown + PNG)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import dsp
from .audio_equalizer import target_curve
from .loudness_normalizer import integrated_loudness

ROWS = [
    # key, label, unit, decimals, "higher is better" (None = neutral / informative)
    ("integrated_lufs", "Integrated loudness", "LUFS", 1, None),
    ("loudness_range_lu", "Loudness range (LRA)", "LU", 1, None),
    ("true_peak_dbtp", "True peak", "dBTP", 1, None),
    ("sample_peak_dbfs", "Sample peak", "dBFS", 1, None),
    ("rms_dbfs", "RMS level", "dBFS", 1, None),
    ("speech_level_dbfs", "Speech level (active frames)", "dBFS", 1, None),
    ("noise_floor_dbfs", "Estimated noise floor", "dBFS", 1, None),
    ("snr_estimate_db", "SNR estimate (speech - noise)", "dB", 1, True),
    ("pause_rel_speech_db", "Noise in pauses rel. to speech", "dB", 1, False),
    ("clipped_samples", "Clipped samples", "", 0, False),
    ("spectral_centroid_hz", "Spectral centroid (speech)", "Hz", 0, None),
    ("low_mid_ratio_db", "Low-mid 250-600 Hz vs 1-4 kHz", "dB", 1, None),
    ("presence_ratio_db", "Presence 2-5 kHz vs 0.3-1 kHz", "dB", 1, None),
    ("hf_ratio_db", "High band 5-12 kHz vs 0.3-4 kHz", "dB", 1, None),
    ("effective_bandwidth_hz", "Effective bandwidth", "Hz", 0, True),
    ("tonal_error_db", "Tonal deviation from reference voice", "dB", 2, False),
]
DNSMOS_ROWS = [("SIG", "DNSMOS SIG (speech quality)"), ("BAK", "DNSMOS BAK (background)"),
               ("OVRL", "DNSMOS OVRL (overall)"), ("P808", "DNSMOS P.808 (overall)")]


def _derived(m: dict) -> dict:
    m = dict(m)
    if m.get("pause_rms_dbfs") is not None and m.get("speech_level_dbfs") is not None:
        m["pause_rel_speech_db"] = m["pause_rms_dbfs"] - m["speech_level_dbfs"]
    centers = np.array(m["band_centers_hz"])
    levels = np.array(m["band_levels_rel_1k_db"])
    sel = (centers >= 125) & (centers <= 8000) & np.isfinite(levels)
    if sel.any():
        tgt = target_curve(centers[sel])
        diff = levels[sel] - tgt
        diff -= np.mean(diff)
        m["tonal_error_db"] = float(np.sqrt(np.mean(diff ** 2)))
    return m


def _fmt(v, dec):
    if v is None:
        return "n/a"
    if isinstance(v, (int, np.integer)) or dec == 0:
        return f"{v:,.0f}"
    return f"{v:.{dec}f}"


def metric_table(before: dict, after: dict) -> list[dict]:
    b, a = _derived(before), _derived(after)
    rows = []
    for key, label, unit, dec, better in ROWS:
        vb, va = b.get(key), a.get(key)
        delta = (va - vb) if isinstance(vb, (int, float)) and isinstance(va, (int, float)) else None
        rows.append({"key": key, "metric": label, "unit": unit, "original": vb, "enhanced": va,
                     "change": delta, "decimals": dec, "higher_is_better": better})
    db_, da = before.get("dnsmos") or {}, after.get("dnsmos") or {}
    for key, label in DNSMOS_ROWS:
        if key in db_ and key in da:
            rows.append({"key": f"dnsmos_{key}", "metric": label, "unit": "MOS", "original": db_[key],
                         "enhanced": da[key], "change": da[key] - db_[key], "decimals": 2,
                         "higher_is_better": True})
    return rows


def interpret(rows: list[dict], result) -> list[str]:
    r = {row["key"]: row for row in rows}
    out = []

    def ch(k):
        return r.get(k, {}).get("change")

    snr = ch("snr_estimate_db")
    if snr is not None:
        if snr > 3:
            out.append(f"Noise: the estimated speech-to-noise ratio improved by {snr:.1f} dB. This is "
                       "level-independent, so it is a real noise reduction and not a volume change.")
        elif snr >= 1.5:
            out.append(f"Noise: small SNR improvement ({snr:+.1f} dB).")
        elif snr > -1.5:
            out.append(f"Noise: the SNR estimate is essentially unchanged ({snr:+.1f} dB; the estimate is "
                       "accurate to about 1.5 dB). Either the recording was already clean or noise "
                       "reduction was off.")
        elif snr >= -3:
            out.append(f"Noise: the SNR estimate is slightly lower ({snr:+.1f} dB). Brightening the voice "
                       "lifts the room tone in the high band along with it, and compression lifts quiet "
                       "passages. Lower the Enhance Voice intensity if the background becomes noticeable.")
        else:
            out.append(f"Warning: the estimated SNR got worse ({snr:+.1f} dB). Listen for amplified "
                       "background or restoration artefacts, and try a lower intensity.")
    pause = ch("pause_rel_speech_db")
    if pause is not None and abs(pause) >= 1:
        out.append(f"Pauses: noise in the same pause frames {'rose' if pause > 0 else 'fell'} by "
                   f"{abs(pause):.1f} dB relative to the speech level.")
    sig, bak, ovr = ch("dnsmos_SIG"), ch("dnsmos_BAK"), ch("dnsmos_OVRL")
    if ovr is not None:
        word = "improved" if ovr > 0.1 else "dropped" if ovr < -0.1 else "is about the same"
        out.append(f"DNSMOS (scored on loudness-matched copies): overall quality {word} "
                   f"({ovr:+.2f}), speech quality SIG {sig:+.2f}, background BAK {bak:+.2f}.")
        if sig is not None and sig < -0.1:
            out.append("Warning: DNSMOS SIG went down, so the speech itself may sound more processed. "
                       "Try a lower Enhance Voice intensity or noise-reduction strength.")
    lm, pr, hf = ch("low_mid_ratio_db"), ch("presence_ratio_db"), ch("hf_ratio_db")
    if lm is not None and pr is not None and hf is not None:
        out.append(f"Tonal balance: low-mids {lm:+.1f} dB, presence {pr:+.1f} dB, high band {hf:+.1f} dB "
                   "(relative measures, independent of volume).")
    te = ch("tonal_error_db")
    if te is not None:
        out.append(f"Deviation from the reference voice spectrum changed by {te:+.2f} dB. The EQ "
                   "targets this reference, so this number shows what the EQ did, not that the "
                   "result sounds better.")
    lufs = r["integrated_lufs"]["enhanced"]
    tp = r["true_peak_dbtp"]["enhanced"]
    s = result.settings
    if s.normalize:
        out.append(f"Loudness: {lufs:.1f} LUFS (target {s.target_lufs:.1f}), true peak {tp:.1f} dBTP "
                   f"(ceiling {s.true_peak_dbtp:.1f}).")
    if r["clipped_samples"]["enhanced"]:
        out.append("Warning: the output contains clipped samples.")
    return out


def _plot(result, path: Path, rows: list[dict]) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    o = dsp.to_mono(result.original).astype(np.float64)
    e = dsp.to_mono(result.enhanced).astype(np.float64)
    lo = integrated_loudness(o, result.original_sr)
    le = integrated_loudness(e, result.enhanced_sr)
    if np.isfinite(lo) and np.isfinite(le):
        o = o * 10 ** ((le - lo) / 20)  # loudness-matched for a fair visual comparison
    fig = plt.figure(figsize=(15, 13))
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 1.3, 1.3, 1.3])
    ax = fig.add_subplot(gs[0, :])
    to = np.arange(len(o)) / result.original_sr
    te = np.arange(len(e)) / result.enhanced_sr
    ax.plot(to, o, lw=0.3, color="#8a8f98", label="original (loudness-matched)")
    ax.plot(te, e, lw=0.3, color="#22c3a6", alpha=0.8, label="enhanced")
    ax.set_xlim(0, max(to[-1], te[-1]))
    ax.set_title("Waveform")
    ax.legend(loc="upper right")
    vmin = -120
    for i, (x, sr, title) in enumerate(((o, result.original_sr, "Original"), (e, result.enhanced_sr, "Enhanced"))):
        a = fig.add_subplot(gs[1 + i, :])
        with np.errstate(divide="ignore"):  # digital silence (edit cuts) has exact zeros
            a.specgram(x, NFFT=2048, Fs=sr, noverlap=1536, cmap="magma", vmin=vmin)
        a.set_ylim(0, min(sr / 2, 22000))
        a.set_ylabel("Hz")
        a.set_title(f"Spectrogram - {title}")
    b = fig.add_subplot(gs[3, 0])
    mb, ma = result.metrics["original"], result.metrics["enhanced"]
    c = np.array(mb["band_centers_hz"])
    b.semilogx(c, mb["band_levels_rel_1k_db"], "-o", ms=3, color="#8a8f98", label="original")
    b.semilogx(np.array(ma["band_centers_hz"]), ma["band_levels_rel_1k_db"], "-o", ms=3,
               color="#22c3a6", label="enhanced")
    b.semilogx(c, target_curve(c), "--", color="#e0a030", label="reference voice")
    b.set_title("Speech spectrum, 1/3 octave (rel. 1 kHz)")
    b.set_xlabel("Hz")
    b.set_ylabel("dB")
    b.grid(alpha=0.3, which="both")
    b.legend()
    d = fig.add_subplot(gs[3, 1])
    eq = result.stages.get("voice_enhancement", {}).get("eq")
    if eq:
        d.semilogx(eq["centers_hz"], eq["applied_db"], "-o", ms=3, color="#22c3a6", label="applied EQ")
        d.semilogx(eq["centers_hz"], eq["correction_db"], ":", color="#8a8f98", label="full correction (100%)")
        d.axhline(0, color="k", lw=0.5)
        d.legend()
    d.set_title("Adaptive EQ")
    d.set_xlabel("Hz")
    d.set_ylabel("dB")
    d.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return path


def write_report(result) -> dict:
    rows = metric_table(result.metrics["original"], result.metrics["enhanced"])
    findings = interpret(rows, result)
    jd = result.job_dir
    png = _plot(result, jd / "comparison.png", rows)
    payload = {
        "input": str(result.input_path), "media_info": result.info.to_dict(),
        "settings": result.settings.to_dict(), "device": result.device,
        "channel_mode": result.channel_mode, "timings": result.timings, "notes": result.notes,
        "stages": result.stages, "metrics": result.metrics, "comparison": rows, "findings": findings,
        "files": {k: str(v) for k, v in result.files.items()},
    }
    jpath = jd / "report.json"
    jpath.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")

    s, i, t = result.settings, result.info, result.timings
    lines = [
        "# Audio Enhancement Report", "",
        f"**Input:** `{result.input_path}`  ",
        f"**Duration:** {i.duration_s:.2f} s · **Source audio:** {i.audio_codec}, {i.sample_rate} Hz, "
        f"{i.channels} ch{f', {i.audio_bitrate_kbps:.0f} kb/s' if i.audio_bitrate_kbps else ''}"
        f"{f' · **Video:** {i.video_codec} {i.width}x{i.height} @ {i.fps:.2f} fps' if i.has_video else ''}  ",
        f"**Device:** {result.device} · **Channel mode:** {result.channel_mode}", "",
        "## Settings", "",
        f"- Normalize loudness: {'on' if s.normalize else 'off'} (target {s.target_lufs} LUFS, "
        f"ceiling {s.true_peak_dbtp} dBTP)",
        f"- Reduce noise: {'on' if s.reduce_noise else 'off'} ({s.noise_model}, strength {s.noise_strength:.0f}%)",
        f"- Enhance voice: {'on' if s.enhance_voice else 'off'} (intensity {s.enhance_intensity:.0f}%, "
        f"AI restoration {'on' if s.ai_restoration else 'off'})", "",
        "## Processing time", "",
        "| Stage | Seconds |", "|---|---:|",
    ]
    for k, v in t.items():
        if k.endswith("_s"):
            lines.append(f"| {k[:-2].replace('_', ' ')} | {v:.2f} |")
    if t.get("real_time_factor") is not None:
        lines.append(f"| **real-time factor** (processing ÷ duration) | {t['real_time_factor']:.2f}× |")
    lines += ["", "## Original vs enhanced", "",
              "| Metric | Original | Enhanced | Change |", "|---|---:|---:|---:|"]
    for row in rows:
        u = f" {row['unit']}" if row["unit"] else ""
        chg = row["change"]
        chs = "" if chg is None else f"{chg:+.{max(row['decimals'], 1) if row['decimals'] else 0}f}"
        lines.append(f"| {row['metric']} | {_fmt(row['original'], row['decimals'])}{u} | "
                     f"{_fmt(row['enhanced'], row['decimals'])}{u} | {chs} |")
    lines += ["", "## Findings", ""] + [f"- {f}" for f in findings]
    lines += [
        "", "## How to read this", "",
        "- Loudness, peaks and RMS change whenever the volume changes. They show that normalisation "
        "worked, not that quality improved.",
        "- SNR, pause noise relative to speech, the tonal ratios and DNSMOS (scored on loudness-matched "
        "copies) are level-independent. Use these to judge quality.",
        "- The noise floor comes from minimum statistics, so it works without pauses. It is excluded "
        "where the audio is digital silence (hard edit cuts).",
        "- DNSMOS P.835 is a neural estimate of listening tests at 16 kHz. It cannot see anything "
        "above 8 kHz, so it cannot rate the restored high band. Always confirm by listening.",
        "", "## Notes", ""] + [f"- {n}" for n in result.notes]
    ve = result.stages.get("voice_enhancement", {})
    if ve.get("active"):
        lines += ["", "## Enhance Voice details", ""]
        rs = ve.get("restoration", {})
        if rs.get("active"):
            for k, chn in enumerate(rs["channels"]):
                lines.append(f"- AI restoration (MossFormer2_SR_48K), channel {k + 1}: kept input below "
                             f"{chn['cutoff_hz']:.0f} Hz, regenerated above. Equal-power mix "
                             f"{rs['amount'] * 100:.0f}%, alignment lag {chn['alignment_lag_samples']} samples.")
        eq = ve.get("eq", {})
        if eq:
            big = [(c, g) for c, g in zip(eq["centers_hz"], eq["applied_db"]) if abs(g) >= 0.5]
            lines.append("- Adaptive EQ (applied): " + (", ".join(f"{c:.0f} Hz {g:+.1f} dB" for c, g in big)
                                                         or "no band changed by more than 0.5 dB"))
            for n in eq.get("notes", []):
                lines.append(f"  - {n}")
        cp = ve.get("compressor", {})
        if cp.get("active"):
            lines.append(f"- Compressor: {cp['ratio']}:1 at {cp['threshold_dbfs']} dBFS, mean gain "
                         f"reduction on speech {cp['mean_gain_reduction_db']} dB, max {cp['max_gain_reduction_db']} dB")
        de = ve.get("deesser", {})
        if de.get("active"):
            lines.append(f"- De-esser: max reduction {de['max_reduction_db']} dB above {de['crossover_hz']:.0f} Hz")
    lo = result.stages.get("loudness", {})
    if lo.get("limiter"):
        lm = lo["limiter"]
        lines.append(f"- Loudness: gain {lo.get('gain_db', 0):+.2f} dB; true-peak limiter "
                     f"{'engaged, max ' + str(lm['max_gain_reduction_db']) + ' dB' if lm['limited'] else 'not needed'}")
    vid = result.stages.get("video")
    if vid:
        lines += ["", "## Video check", "",
                  f"- Video packets bit-identical to the source: **{vid['video_packets_identical']}**",
                  f"- Duration: source {vid['duration_original_s']} s, output {vid['duration_output_s']} s",
                  f"- Output audio: {vid['audio_codec_output']} @ {vid['audio_sample_rate_output']} Hz"]
    lines += ["", "## Files", ""] + [f"- {k}: `{v}`" for k, v in result.files.items()]
    lines += ["", f"![comparison]({png.name})", ""]
    mpath = jd / "report.md"
    mpath.write_text("\n".join(lines), encoding="utf-8")
    return {"report_json": jpath, "report_md": mpath, "report_png": png}
