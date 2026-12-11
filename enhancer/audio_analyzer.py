"""Objective audio measurements used for the before/after comparison.

All level-dependent numbers (LUFS, dBFS) are reported, but the quality judgement
relies on level-independent measures so that "louder" is never mistaken for
"better":

* SNR estimate      - speech level minus estimated noise floor (dB)
* noise in pauses   - RMS of the *same* pause frames in both versions
* DNSMOS P.835      - computed on loudness-matched copies
* spectral balance  - band levels relative to the 1 kHz band
"""
from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi
import scipy.signal as ss
import soxr

from . import dsp
from .loudness_normalizer import (integrated_loudness, loudness_range, sample_peak_dbfs,
                                  true_peak_dbtp)

# The minimum of a smoothed periodogram underestimates the mean noise power.
# Calibrated on 30 s of stationary white and pink noise at 44.1 and 48 kHz with
# the smoothing below (bias 5.9 dB, spread 1.2 dB). Variance is reduced mostly
# across frequency: heavy smoothing over time would keep the estimate from
# reaching the floor inside short speech pauses. Checked by
# tests/test_dsp.py::test_noise_floor_estimate_is_calibrated and
# ::test_noise_floor_found_under_continuous_speech.
MIN_STATS_BIAS = 3.9
_FREQ_SMOOTH_BINS = 5
_TIME_SMOOTH = 0.3


def noise_psd_min_stats(x_mono: np.ndarray, sr: int, window_s: float = 1.5):
    """Noise PSD by minimum statistics (works even without speech pauses).

    Digital silence (hard edit cuts) is excluded, so it cannot fake a perfect
    noise floor. Returns ``(f, psd)`` in the same density units as ``dsp.ltas``.
    """
    nfft = int(2 ** np.ceil(np.log2(0.021 * sr)))
    f, _, sxx = ss.spectrogram(x_mono.astype(np.float64), sr, window="hann", nperseg=nfft,
                               noverlap=nfft // 2, scaling="density", mode="psd")
    df = f[1] - f[0]
    valid = dsp.db(sxx.sum(axis=0) * df) > dsp.SILENCE_DB
    if valid.sum() < 20:
        return f, np.full_like(f, 1e-14)
    s = ndi.uniform_filter1d(sxx[:, valid], size=_FREQ_SMOOTH_BINS, axis=0, mode="nearest")
    s = ss.lfilter([1 - _TIME_SMOOTH], [1, -_TIME_SMOOTH], s, axis=1)
    hop_s = (nfft // 2) / sr
    d = max(5, int(round(window_s / hop_s)))
    mins = ndi.minimum_filter1d(s, size=d, axis=1, mode="nearest")
    return f, np.median(mins, axis=1) * MIN_STATS_BIAS


def spectral_summary(x_mono: np.ndarray, sr: int, sample_mask: np.ndarray | None) -> dict:
    f, p = dsp.ltas(x_mono, sr, sample_mask)
    centers = dsp.third_octave_centers(63.0, min(16000.0, sr / 2 * 0.9))
    bands = dsp.band_levels(f, p, centers)
    ref = bands[np.argmin(np.abs(centers - 1000))]
    sel = (f >= 50) & (f <= min(16000, sr / 2))
    centroid = float(np.sum(f[sel] * p[sel]) / max(np.sum(p[sel]), dsp.EPS))

    def e(lo, hi):
        m = (f >= lo) & (f < hi)
        return float(np.sum(p[m])) + dsp.EPS

    smooth = dsp.smooth_log_spectrum(f, dsp.db(p), 6.0)
    above = np.where((smooth >= np.max(smooth) - 50.0) & (f > 1000))[0]
    bw = float(f[above[-1]]) if above.size else float(sr / 2)
    return {
        "band_centers_hz": np.round(centers, 1).tolist(),
        "band_levels_rel_1k_db": np.round(bands - ref, 2).tolist(),
        "spectral_centroid_hz": round(centroid, 1),
        "presence_ratio_db": round(float(dsp.db(e(2000, 5000) / e(300, 1000))), 2),
        "hf_ratio_db": round(float(dsp.db(e(5000, 12000) / e(300, 4000))), 2),
        "low_mid_ratio_db": round(float(dsp.db(e(250, 600) / e(1000, 4000))), 2),
        "effective_bandwidth_hz": round(bw, 0),
    }


def analyze(audio: np.ndarray, sr: int, frame_masks: dict | None = None,
            with_dnsmos: bool = False) -> dict:
    """Measure one signal. ``frame_masks`` (from ``dsp.activity_masks`` of a reference
    signal) lets two versions be measured on exactly the same speech/pause frames."""
    x = dsp.as_2d(audio).astype(np.float32)
    mono = dsp.to_mono(x)
    times, pdb = dsp.frame_power_db(mono, sr)
    own = dsp.activity_masks(pdb)
    masks = frame_masks if frame_masks is not None else own
    n = min(len(pdb), len(masks["speech"]))
    speech, pause, valid = masks["speech"][:n], masks["pause"][:n], own["valid"][:n]
    pw = 10 ** (pdb[:n] / 10)

    f_n, noise = noise_psd_min_stats(mono, sr)
    noise_db = float(dsp.db(np.sum(noise) * (f_n[1] - f_n[0])))
    speech_db = float(dsp.db(np.mean(pw[speech]))) if speech.any() else None
    pause_mask_valid = pause & valid
    pause_s = float(pause.sum() * 0.01)
    pause_db = float(dsp.db(np.mean(pw[pause_mask_valid]))) if pause_mask_valid.sum() >= 10 else None
    if pause.sum() >= 10 and not pause_mask_valid.any():
        pause_db = dsp.SILENCE_DB  # pauses became digital silence

    smask = dsp.frames_to_samples(speech, sr, len(mono))
    lra = loudness_range(x, sr)
    out = {
        "sample_rate": sr,
        "channels": int(x.shape[1]),
        "duration_s": round(len(x) / sr, 3),
        "integrated_lufs": round(integrated_loudness(x, sr), 2),
        "loudness_range_lu": round(lra, 2) if lra is not None else None,
        "true_peak_dbtp": round(true_peak_dbtp(x, sr), 2),
        "sample_peak_dbfs": round(sample_peak_dbfs(x), 2),
        "rms_dbfs": round(dsp.rms_db(x), 2),
        "speech_level_dbfs": round(speech_db, 2) if speech_db is not None else None,
        "noise_floor_dbfs": round(noise_db, 2),
        "snr_estimate_db": round(speech_db - noise_db, 2) if speech_db is not None else None,
        "pause_seconds": round(pause_s, 2),
        "pause_rms_dbfs": round(pause_db, 2) if pause_db is not None else None,
        "speech_seconds": round(float(speech.sum() * 0.01), 2),
        "digital_silence_seconds": round(float((~own["valid"]).sum() * 0.01), 2),
        "clipped_samples": int(np.sum(np.abs(x) >= 0.9999)),
        "dc_offset": round(float(np.mean(mono)), 6),
    }
    if x.shape[1] == 2:
        out["lr_correlation"] = round(float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]), 5)
    out.update(spectral_summary(mono, sr, smask))
    if with_dnsmos:
        out["dnsmos"] = dnsmos_loudness_matched(x, sr)
    return out


def dnsmos_loudness_matched(audio: np.ndarray, sr: int, ref_lufs: float = -26.0) -> dict | None:
    """DNSMOS on a copy normalised to ``ref_lufs`` so level differences cannot bias it."""
    from . import dnsmos

    x = dsp.to_mono(dsp.as_2d(audio)).astype(np.float64)
    lufs = integrated_loudness(x, sr)
    if not np.isfinite(lufs):
        return None
    x = x * 10 ** ((ref_lufs - lufs) / 20)
    x16 = soxr.resample(x, sr, dnsmos.SR, quality="HQ")
    peak = np.max(np.abs(x16))
    if peak > 0.99:
        x16 = x16 * (0.99 / peak)
    try:
        return dnsmos.score(x16)
    except Exception as exc:  # scoring is informative only; never fail the pipeline
        return {"error": str(exc)}


def reference_masks(audio: np.ndarray, sr: int) -> dict:
    mono = dsp.to_mono(dsp.as_2d(audio))
    _, pdb = dsp.frame_power_db(mono, sr)
    return dsp.activity_masks(pdb)


def compare(original: np.ndarray, sr_o: int, enhanced: np.ndarray, sr_e: int,
            with_dnsmos: bool = True) -> dict:
    """Measure both versions on the same speech/pause frames (taken from the original).

    Spectral estimators depend slightly on the sample rate (FFT bin layout), so the
    original is analysed after the same transparent resampling the pipeline uses.
    Without this, a pure gain change showed a +1.3 dB "SNR improvement" between a
    44.1 kHz original and its 48 kHz output. Peaks are still measured at the native rate.
    """
    if sr_o != sr_e:
        orig_eval = soxr.resample(original, sr_o, sr_e, quality="VHQ").astype(np.float32)
    else:
        orig_eval = original
    masks = reference_masks(orig_eval, sr_e)
    before = analyze(orig_eval, sr_e, masks, with_dnsmos)
    x = dsp.as_2d(original)
    before.update({"sample_rate": sr_o, "true_peak_dbtp": round(true_peak_dbtp(x, sr_o), 2),
                   "sample_peak_dbfs": round(sample_peak_dbfs(x), 2),
                   "clipped_samples": int(np.sum(np.abs(x) >= 0.9999)), "analysed_at_hz": sr_e})
    after = analyze(enhanced, sr_e, masks, with_dnsmos)
    return {"original": before, "enhanced": after}
