"""Gentle dynamics for speech: a soft-knee compressor and an adaptive de-esser.

Both are deliberately conservative. The compressor threshold is set relative to
the measured speech level, so it reacts the same way to quiet and loud
recordings, and gain reduction is capped. The de-esser only touches sibilants
that are louder than the recording's own typical sibilance, so it tames harsh
"s" sounds (which a presence/air boost can expose) without lisping.
"""
from __future__ import annotations

import numpy as np

from . import dsp


def speech_level_db(audio: np.ndarray, sr: int) -> float:
    mono = dsp.to_mono(audio)
    _, pdb = dsp.frame_power_db(mono, sr)
    m = dsp.activity_masks(pdb)["speech"]
    if m.sum() == 0:
        return dsp.rms_db(mono)
    return float(dsp.db(np.mean(10 ** (pdb[m] / 10))))


def compress(audio: np.ndarray, sr: int, intensity: float) -> tuple[np.ndarray, dict]:
    """Soft-knee RMS compressor, stereo-linked. ``intensity`` in 0..1."""
    k = float(np.clip(intensity, 0.0, 1.0))
    if k <= 0:
        return audio, {"active": False}
    level = speech_level_db(audio, sr)
    ratio = 1.0 + 1.5 * k                 # 1.0 .. 2.5 : 1
    thr = level + 3.0 - 6.0 * k           # +3 dB .. -3 dB around speech level
    knee = 6.0
    max_gr = 3.0 + 5.0 * k                # cap 3 .. 8 dB
    x2 = dsp.as_2d(audio).astype(np.float64)
    env = np.max(np.stack([dsp.power_envelope(x2[:, c], sr, 0.010) for c in range(x2.shape[1])]), axis=0)
    lvl = dsp.db(env)
    over = lvl - thr
    slope = 1.0 / ratio - 1.0
    gr = np.where(2 * over < -knee, 0.0,
                  np.where(2 * np.abs(over) <= knee, slope * (over + knee / 2) ** 2 / (2 * knee), slope * over))
    gr = np.maximum(gr, -max_gr)
    att, rel = dsp.one_pole_coef(0.008, sr), dsp.one_pole_coef(0.150, sr)
    g = dsp.smooth_gain_db(gr, att, rel)
    _, pdb = dsp.frame_power_db(dsp.to_mono(x2), sr)
    smask = dsp.frames_to_samples(dsp.activity_masks(pdb)["speech"], sr, len(g))
    mean_gr = float(-np.mean(g[smask])) if smask.any() else 0.0
    # Compression plus the stage's loudness make-up would lift everything quiet,
    # including the noise in pauses, by about the mean gain reduction. A gentle
    # downward expansion of the same amount below the speech range keeps the noise
    # floor where it was relative to the voice.
    w = np.clip(((level - 20.0) - lvl) / 12.0, 0.0, 1.0)
    g = dsp.smooth_gain_db(np.minimum(gr, 0.0) - mean_gr * w, att, rel)
    y = x2 * (10 ** (g / 20))[:, None]
    stats = {
        "active": True, "ratio": round(ratio, 2), "threshold_dbfs": round(thr, 1),
        "speech_level_dbfs": round(level, 1),
        "mean_gain_reduction_db": round(mean_gr, 2),
        "max_gain_reduction_db": round(float(-np.min(gr)), 2),
        "pause_expansion_db": round(mean_gr, 2),
    }
    return (y if audio.ndim == 2 else y[:, 0]).astype(np.float32), stats


def deess(audio: np.ndarray, sr: int, intensity: float, crossover_hz: float = 5500.0) -> tuple[np.ndarray, dict]:
    """Adaptive split-band de-esser. ``intensity`` in 0..1 (max 6 dB reduction)."""
    k = float(np.clip(intensity, 0.0, 1.0))
    if k <= 0 or sr < 2.5 * crossover_hz:
        return audio, {"active": False}
    x2 = dsp.as_2d(audio).astype(np.float64)
    low, high = dsp.zero_phase_crossover(x2, sr, crossover_hz)
    env_h = dsp.power_envelope(dsp.to_mono(high), sr, 0.003)
    env_f = dsp.power_envelope(dsp.to_mono(x2), sr, 0.003)
    h_db = dsp.db(env_h)
    sib = (h_db - dsp.db(env_f)) > -6.0          # high band dominates -> sibilant
    if sib.sum() < 0.05 * sr:
        return audio, {"active": False, "reason": "no sibilance detected"}
    thr = float(np.percentile(h_db[sib], 60))     # only the louder-than-typical sibilants
    over = np.where(sib, h_db - thr, 0.0)
    red = np.where(over > 0, -over * (1 - 1 / 3.0), 0.0)
    red = np.maximum(red, -6.0 * k)
    red = dsp.smooth_gain_db(red, dsp.one_pole_coef(0.001, sr), dsp.one_pole_coef(0.040, sr))
    y = low + high * (10 ** (red / 20))[:, None]
    stats = {"active": True, "crossover_hz": crossover_hz,
             "max_reduction_db": round(float(-np.min(red)), 2),
             "sibilant_seconds": round(float(sib.sum() / sr), 2)}
    return (y if audio.ndim == 2 else y[:, 0]).astype(np.float32), stats
