"""Enhance Voice: AI speech restoration + adaptive voice processing.

Stages (each scaled by the intensity slider, 0 % = bit-exact bypass):

1. **AI bandwidth restoration** - ClearerVoice-Studio ``MossFormer2_SR_48K``
   (MossFormer2 + HiFi-GAN-style generator). It predicts a full-band 48 kHz
   speech spectrum from the input and synthesises the missing/dull high band,
   which is what makes muffled, band-limited voice sound open and present again.
   Like the official ``bandwidth_sub`` step, everything below the detected
   effective bandwidth is kept from the input (so the speaker's voice is not
   re-synthesised), only the band above it is regenerated. Differences from the
   official decoding loop:

   * overlapping windows with raised-cosine crossfades (the official loop butts
     4 s windows together, which produced audible clicks at the joins),
   * the generated band is time-aligned to the input before use,
   * intensity blends original and generated high band with an equal-power law
     (they are uncorrelated, so a linear mix would dip in level mid-way),
   * the generated band is only used where the input actually contains speech:
     the model also synthesises faint hiss in pauses (+19 dB above 8 kHz on the
     test video), which this gating removes.

2. **Adaptive tonal EQ** (``audio_equalizer``) - measured after restoration.
3. **De-esser** - tames sibilants the presence/air boost could expose.
4. **Compressor** - gentle, threshold relative to the speech level.

The stage is loudness-neutral: its output has the same integrated loudness as
its input, so a better score can never come from simply being louder.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from . import dsp
from .audio_compressor import compress, deess
from .audio_equalizer import apply_tonal_eq, design_tonal_eq
from .config import PROCESSING_SR
from .loudness_normalizer import integrated_loudness
from .model_store import load_clearvoice

SR_WINDOW_S = 10.0
SR_OVERLAP_S = 1.0
MIN_CUTOFF_HZ = 4000.0
MAX_CUTOFF_HZ = 12000.0


def detect_restoration_cutoff(x_mono: np.ndarray, sr: int = PROCESSING_SR) -> float:
    """Crossover between kept input and regenerated band.

    Uses ClearerVoice's own criterion (frequency below which 99 % of the speech
    energy lies), clamped to 4-12 kHz so the core of the voice is always kept.
    """
    from clearvoice.utils.bandwidth_sub import detect_bandwidth

    exc = dsp.loudest_excerpt(x_mono, sr, 30.0)
    _, f_high = detect_bandwidth(np.asarray(x_mono[exc], dtype=np.float64), sr)
    return float(np.clip(f_high, MIN_CUTOFF_HZ, MAX_CUTOFF_HZ))


def generate_fullband(x_mono: np.ndarray, log: Optional[Callable] = None,
                      progress: Optional[Callable[[float], None]] = None) -> np.ndarray:
    """Run MossFormer2_SR_48K over overlapping windows; returns the generated waveform."""
    import torch
    from clearvoice.utils.decode import get_mel

    net = load_clearvoice("MossFormer2_SR_48K", log)
    sr = PROCESSING_SR
    n = len(x_mono)
    win, overlap = int(SR_WINDOW_S * sr), int(SR_OVERLAP_S * sr)
    out = np.zeros(n, dtype=np.float64)
    segments = list(dsp.overlap_add_windows(n, win, overlap))
    x_t = torch.from_numpy(np.ascontiguousarray(x_mono, dtype=np.float32))
    for i, (s, e, fin, fout) in enumerate(segments):
        seg = x_t[s:e]
        with torch.inference_mode():
            mel = get_mel(seg.unsqueeze(0), net.args)
            feat = net.model[0](mel.to(net.device))
            y = net.model[1](feat).squeeze().float().cpu().numpy()
        y = y[: e - s] if len(y) >= e - s else np.pad(y, (0, e - s - len(y)))
        w = np.ones(e - s)
        if fin:
            w[:fin] = dsp.raised_cosine(fin)
        if fout:
            w[-fout:] = dsp.raised_cosine(fout)[::-1]
        out[s:e] += y * w
        if progress:
            progress((i + 1) / len(segments))
    return out.astype(np.float32)


def speech_presence_gain(x_mono: np.ndarray, sr: int, lo_db: float = 6.0, hi_db: float = 18.0) -> np.ndarray:
    """Per-sample 0..1 weight that is 1 where the input clearly contains speech and
    0 where it sits at its noise floor.

    The restoration model also synthesises faint high-band hiss in pauses, where
    real speech has no high band (measured +19 dB above 8 kHz on the test video).
    Weighting the generated band with this curve keeps the restored brightness on
    speech, including weak fricatives, without lifting the noise floor.
    """
    from .audio_analyzer import noise_psd_min_stats

    f, noise = noise_psd_min_stats(x_mono, sr)
    floor_db = float(dsp.db(np.sum(noise) * (f[1] - f[0])))
    times, pdb = dsp.frame_power_db(x_mono, sr, frame_s=0.010, hop_s=0.005)
    g = np.clip((pdb - floor_db - lo_db) / (hi_db - lo_db), 0.0, 1.0)
    g = np.interp(np.arange(len(x_mono)) / sr, times, g)
    a = dsp.one_pole_coef(0.015, sr)                 # ~15 ms, applied forward and backward (zero phase)
    import scipy.signal as ss

    return np.clip(ss.filtfilt([1 - a], [1, -a], g), 0.0, 1.0)


def restore_bandwidth(audio: np.ndarray, amount: float, log: Optional[Callable] = None,
                      progress: Optional[Callable[[float], None]] = None,
                      cache: Optional[dict] = None, cache_key=None) -> tuple[np.ndarray, dict]:
    """AI bandwidth restoration for ``[samples, channels]`` 48 kHz audio.

    The generated waveform depends only on the input, not on ``amount``; pass a
    ``cache`` dict + ``cache_key`` to reuse it when only the intensity changes.
    """
    sr = PROCESSING_SR
    k = float(np.clip(amount, 0.0, 1.0))
    if k <= 0:
        return audio, {"active": False}
    channels = audio.shape[1]
    out = np.empty_like(audio)
    info = {"active": True, "model": "MossFormer2_SR_48K", "amount": k, "channels": []}
    g_gen_max = np.sin(k * np.pi / 2)
    for ch in range(channels):
        x = audio[:, ch].astype(np.float32)
        sub = None
        if progress:
            sub = lambda p, ch=ch: progress((ch + p) / channels)  # noqa: E731
        key = (cache_key, ch, len(x)) if cache is not None and cache_key is not None else None
        if key is not None and key in cache:
            gen = cache[key]
            if log:
                log("Reusing cached AI restoration (only the intensity changed)")
        else:
            gen = generate_fullband(x, log, sub)
            if key is not None:
                cache[key] = gen
        cutoff = detect_restoration_cutoff(x, sr)
        # align generated audio to the input using the band both contain
        exc = dsp.loudest_excerpt(x, sr, 12.0)
        ref_b = dsp.zero_phase_bandpass(x[exc].astype(np.float64), sr, 300.0, min(cutoff, 4000.0))
        gen_b = dsp.zero_phase_bandpass(gen[exc].astype(np.float64), sr, 300.0, min(cutoff, 4000.0))
        lag, corr = dsp.estimate_lag(ref_b, gen_b, max_lag=960)
        if lag != 0 and corr > 0.3:
            gen = dsp.shift(gen, lag)
        low_x, high_x = dsp.zero_phase_crossover(x.astype(np.float64), sr, cutoff)
        _, high_g = dsp.zero_phase_crossover(gen.astype(np.float64), sr, cutoff)
        presence = speech_presence_gain(x, sr)
        w_gen = g_gen_max * presence                      # generated band only where speech is
        w_orig = np.sqrt(np.clip(1.0 - w_gen ** 2, 0.0, 1.0))   # equal power per sample
        y = low_x + w_orig * high_x + w_gen * high_g
        out[:, ch] = y.astype(np.float32)
        info["channels"].append({
            "cutoff_hz": round(cutoff, 1), "alignment_lag_samples": int(lag) if corr > 0.3 else 0,
            "alignment_corr": round(corr, 3),
            "speech_gated_fraction": round(float(np.mean(presence < 0.5)), 3),
            "high_band_original_dbfs": round(dsp.rms_db(high_x), 2),
            "high_band_generated_dbfs": round(dsp.rms_db(high_g), 2),
        })
    return out, info


def enhance_voice(audio: np.ndarray, intensity: float, ai_restoration: bool = True,
                  noise_psd: Optional[tuple] = None, log: Optional[Callable] = None,
                  progress: Optional[Callable[[float], None]] = None,
                  cache: Optional[dict] = None, cache_key=None) -> tuple[np.ndarray, dict]:
    """Full Enhance Voice stage. ``intensity`` 0-100 %. Loudness-neutral."""
    sr = PROCESSING_SR
    k = float(np.clip(intensity, 0, 100)) / 100.0
    if k <= 0:
        return audio, {"active": False}
    details: dict = {"active": True, "intensity": round(k * 100)}
    lufs_in = integrated_loudness(audio, sr)
    y = audio
    if ai_restoration:
        sub = (lambda p: progress(0.9 * p)) if progress else None
        y, details["restoration"] = restore_bandwidth(y, k, log, sub, cache, cache_key)
    else:
        details["restoration"] = {"active": False}
    if log:
        log("Adaptive EQ, de-esser and compressor...")
    eq = design_tonal_eq(dsp.to_mono(y), sr, k, noise_psd)
    y = apply_tonal_eq(y, sr, eq)
    details["eq"] = eq.to_dict()
    y, details["deesser"] = deess(y, sr, k)
    y, details["compressor"] = compress(y, sr, k)
    lufs_out = integrated_loudness(y, sr)
    if np.isfinite(lufs_in) and np.isfinite(lufs_out):
        y = (y * 10 ** ((lufs_in - lufs_out) / 20)).astype(np.float32)
        details["loudness_compensation_db"] = round(lufs_in - lufs_out, 2)
    if progress:
        progress(1.0)
    return y, details
