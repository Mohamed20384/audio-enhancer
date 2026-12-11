"""ITU-R BS.1770 loudness normalisation with a true-peak lookahead limiter.

* Integrated loudness / loudness range: ``pyloudnorm`` (BS.1770-4 K-weighting,
  gating, EBU Tech 3342 LRA).
* True peak: 4x polyphase oversampling, as recommended by BS.1770-4 Annex 2.
* Limiter: non-causal (offline) lookahead limiter. The required gain is computed
  from the oversampled peak envelope, spread over the lookahead window so it is
  reached *before* each peak, then released smoothly. Because the gain is
  applied without delay, timing (and A/V sync) is untouched.
"""
from __future__ import annotations

import numpy as np
import pyloudnorm as pyln
import scipy.ndimage as ndi
import scipy.signal as ss
from numba import njit

from . import dsp


def integrated_loudness(audio: np.ndarray, sr: int) -> float:
    x = dsp.as_2d(audio).astype(np.float64)
    if len(x) < int(0.5 * sr):
        x = np.pad(x, ((0, int(0.5 * sr) - len(x)), (0, 0)))
    val = pyln.Meter(sr).integrated_loudness(x)
    return float(val) if np.isfinite(val) else float("-inf")


def loudness_range(audio: np.ndarray, sr: int) -> float | None:
    x = dsp.as_2d(audio).astype(np.float64)
    if len(x) < 4 * sr:
        return None
    try:
        val = pyln.Meter(sr).loudness_range(x)
        return float(val) if np.isfinite(val) else None
    except Exception:
        return None


def true_peak_envelope(audio: np.ndarray, sr: int, oversample: int = 4, block_s: float = 10.0) -> np.ndarray:
    """Per-sample true-peak magnitude (max over channels and oversampled points)."""
    x = dsp.as_2d(audio).astype(np.float32)
    n = len(x)
    pad = 64
    block = int(block_s * sr)
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, block):
        e = min(n, s + block)
        a, b = max(0, s - pad), min(n, e + pad)
        up = ss.resample_poly(x[a:b], oversample, 1, axis=0)
        mag = np.abs(up).max(axis=1).reshape(b - a, oversample).max(axis=1)
        out[s:e] = np.maximum(mag[s - a: s - a + (e - s)], np.abs(x[s:e]).max(axis=1))
    return out


def true_peak_dbtp(audio: np.ndarray, sr: int) -> float:
    return float(20 * np.log10(max(float(true_peak_envelope(audio, sr).max()), 1e-9)))


def sample_peak_dbfs(audio: np.ndarray) -> float:
    return float(20 * np.log10(max(float(np.max(np.abs(audio))), 1e-9)))


@njit(cache=True)
def _release(gain, rel_coef):
    out = np.empty_like(gain)
    g = 1.0
    for i in range(gain.shape[0]):
        t = gain[i]
        if t < g:
            g = t
        else:
            g = rel_coef * g + (1.0 - rel_coef) * t
        out[i] = g
    return out


def limit_true_peak(audio: np.ndarray, sr: int, ceiling_dbtp: float = -1.0,
                    lookahead_ms: float = 1.5, release_ms: float = 80.0) -> tuple[np.ndarray, dict]:
    ceiling = 10 ** (ceiling_dbtp / 20)
    x = dsp.as_2d(audio).astype(np.float64)
    target = ceiling
    stats = {"limited": False, "max_gain_reduction_db": 0.0, "samples_limited": 0, "iterations": 0}
    y = x
    for it in range(4):
        env = true_peak_envelope(y, sr).astype(np.float64)
        if env.max() <= ceiling * 1.0001:
            break
        L = max(2, int(round(lookahead_ms * 1e-3 * sr)))
        req = np.minimum(1.0, target / np.maximum(env, 1e-12))
        m = ndi.minimum_filter1d(req, size=2 * L + 1, mode="nearest")
        csum = np.concatenate([np.zeros(L), np.cumsum(m)])
        avg = (csum[L:] - csum[:-L]) / L                    # backward moving average of length L
        avg[: L - 1] = np.minimum.accumulate(m[: L - 1]) if L > 1 else avg[: L - 1]
        g = _release(np.minimum(avg, req), dsp.one_pole_coef(release_ms * 1e-3, sr))
        y = y * g[:, None]
        stats["limited"] = True
        stats["iterations"] = it + 1
        stats["samples_limited"] += int(np.sum(g < 0.9999))
        stats["max_gain_reduction_db"] = max(stats["max_gain_reduction_db"], float(-20 * np.log10(g.min())))
        target *= 0.998  # tiny safety margin for inter-sample overshoot on the next pass
    stats["max_gain_reduction_db"] = round(stats["max_gain_reduction_db"], 2)
    out = y if audio.ndim == 2 else y[:, 0]
    return out.astype(np.float32), stats


def normalize_loudness(audio: np.ndarray, sr: int, target_lufs: float = -23.0,
                       ceiling_dbtp: float = -1.0) -> tuple[np.ndarray, dict]:
    """Gain to ``target_lufs`` integrated loudness, then true-peak limiting."""
    before = integrated_loudness(audio, sr)
    info = {"target_lufs": target_lufs, "ceiling_dbtp": ceiling_dbtp, "input_lufs": before}
    if not np.isfinite(before):
        info["skipped"] = "audio is silent"
        return audio, info
    x = audio.astype(np.float64)

    def attempt(g_db):
        o, st = limit_true_peak(x * 10 ** (g_db / 20), sr, ceiling_dbtp)
        return o, st, integrated_loudness(o, sr)

    # Loudness after limiting rises monotonically with pre-gain, so a secant search
    # converges in a few passes even when the limiter has to work hard.
    g0 = target_lufs - before
    out, lim_stats, lufs = attempt(g0)
    history = [(g0, lufs)]
    gain_db = g0
    for _ in range(8):
        err = target_lufs - lufs
        if abs(err) <= 0.05 or not lim_stats["limited"]:
            break
        if len(history) >= 2 and history[-1][0] != history[-2][0]:
            (ga, la), (gb, lb) = history[-2], history[-1]
            slope = max((lb - la) / (gb - ga), 0.05)
        else:
            slope = 1.0
        gain_db = min(gain_db + err / slope, g0 + 24.0)
        out, lim_stats, lufs = attempt(gain_db)
        history.append((gain_db, lufs))
    info.update({
        "gain_db": round(gain_db, 2),
        "output_lufs": round(lufs, 2),
        "output_true_peak_dbtp": round(true_peak_dbtp(out, sr), 2),
        "limiter": lim_stats,
        "passes": len(history),
    })
    if abs(target_lufs - lufs) > 0.3:
        info["warning"] = (f"Reached {lufs:.1f} LUFS instead of {target_lufs:.1f}: the peaks leave no "
                           "room under the true-peak ceiling without heavy limiting.")
    elif lim_stats.get("max_gain_reduction_db", 0) > 10:
        info["warning"] = (f"Target reached but the limiter needed up to {lim_stats['max_gain_reduction_db']} dB "
                           "of gain reduction; consider a lower LUFS target or more Enhance Voice compression.")
    return out.astype(np.float32), info


def safety_limit(audio: np.ndarray, sr: int, ceiling_dbtp: float = -1.0) -> tuple[np.ndarray, dict]:
    """Only limit if the signal actually exceeds the ceiling (used when normalisation is off)."""
    tp = true_peak_dbtp(audio, sr)
    if tp <= ceiling_dbtp:
        return audio, {"limited": False, "true_peak_dbtp": round(tp, 2)}
    out, st = limit_true_peak(audio, sr, ceiling_dbtp)
    st["true_peak_before_dbtp"] = round(tp, 2)
    return out, st
