"""Fast unit tests for the DSP building blocks (no AI models needed)."""
import numpy as np
import pytest
import scipy.signal as ss

from enhancer import dsp
from enhancer.audio_analyzer import analyze, noise_psd_min_stats
from enhancer.audio_compressor import compress, deess
from enhancer.audio_equalizer import apply_tonal_eq, design_tonal_eq
from enhancer.loudness_normalizer import (integrated_loudness, limit_true_peak, normalize_loudness,
                                          true_peak_dbtp)

SR = 48000
rng = np.random.default_rng(1234)


def pink(n, level_db=-30.0):
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1, -2.494956002, 2.017265875, -0.522189400]
    x = ss.lfilter(b, a, rng.standard_normal(n))
    return (x / np.sqrt(np.mean(x ** 2)) * 10 ** (level_db / 20)).astype(np.float32)


def speechlike(seconds=12.0, sr=SR, f0=120.0, noise_db=-60.0):
    """Harmonic 'syllables' (4 per second, formant-shaped) with gaps, plus pink noise."""
    t = np.arange(int(seconds * sr)) / sr
    f = f0 * (1 + 0.05 * np.sin(2 * np.pi * 0.7 * t))
    phase = 2 * np.pi * np.cumsum(f) / sr
    v = sum(np.sin(k * phase) / k for k in range(1, 30))
    b, a = ss.butter(2, [300, 3500], "bandpass", fs=sr)
    v = ss.lfilter(b, a, v)
    env = (np.sin(2 * np.pi * 2.0 * t) > 0.1).astype(float)
    env = ss.lfilter([0.02], [1, -0.98], env)
    x = v * env
    x = x / np.max(np.abs(x)) * 0.5
    return (x + pink(len(x), noise_db)).astype(np.float32)


def test_crossover_is_lossless():
    x = rng.standard_normal((SR * 2, 2))
    lo, hi = dsp.zero_phase_crossover(x, SR, 5000)
    assert np.allclose(lo + hi, x, atol=1e-12)


def test_fir_eq_zero_phase_and_flat_identity():
    x = speechlike(3)
    h = dsp.fir_from_db_curve(np.array([100, 1000, 10000]), np.zeros(3), SR, 4095)
    y = dsp.apply_fir_zero_phase(x, h)
    assert np.max(np.abs(y - x)) < 1e-3
    h2 = dsp.fir_from_db_curve(np.array([100, 1000, 3000, 10000]), np.array([-3, 0, 4, 2]), SR, 4095)
    y2 = dsp.apply_fir_zero_phase(x, h2)
    lag, corr = dsp.estimate_lag(x, y2, 200)
    assert lag == 0 and corr > 0.9


def test_overlap_add_weights_sum_to_one():
    n, win, ov = 1_000_003, 100_000, 7_000
    acc = np.zeros(n)
    for s, e, fin, fout in dsp.overlap_add_windows(n, win, ov):
        w = np.ones(e - s)
        if fin:
            w[:fin] = dsp.raised_cosine(fin)
        if fout:
            w[-fout:] = dsp.raised_cosine(fout)[::-1]
        acc[s:e] += w
    assert np.allclose(acc, 1.0, atol=1e-9)


def test_limiter_ceiling_alignment_and_transparency():
    x = 0.3 * speechlike(6)
    t = np.arange(300) / SR
    x[SR * 2: SR * 2 + 300] += (0.95 * np.sin(2 * np.pi * 3000 * t)).astype(np.float32)  # loud transient
    assert true_peak_dbtp(x, SR) > -1.0
    y, st = limit_true_peak(x, SR, -1.0)
    assert len(y) == len(x)
    assert true_peak_dbtp(y, SR) <= -1.0 + 0.05
    assert st["limited"]
    quiet = slice(SR * 4, SR * 5)  # far from the peaks: untouched
    assert np.max(np.abs(y[quiet] - x[quiet])) < 1e-6


def modulated_pink(seconds=15.0):
    """Pink noise with a syllable-rate envelope: PLR ~14 dB, like real speech."""
    t = np.arange(int(seconds * SR)) / SR
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 3.0 * t)
    return (pink(len(t), -30.0) * env).astype(np.float32)


@pytest.mark.parametrize("target", [-23.0, -16.0, -14.0])
def test_normalize_hits_target_and_peak(target):
    x = modulated_pink()
    y, info = normalize_loudness(x, SR, target, -1.0)
    assert abs(integrated_loudness(y, SR) - target) <= 0.15
    assert true_peak_dbtp(y, SR) <= -0.95
    assert "warning" not in info


def test_normalize_warns_when_target_needs_distortion():
    x = 0.1 * speechlike(15)  # synthetic harmonics: PLR ~18 dB
    y, info = normalize_loudness(x, SR, -10.0, -1.0)
    assert true_peak_dbtp(y, SR) <= -0.95          # the ceiling always wins
    assert "warning" in info


def test_noise_floor_estimate_is_calibrated():
    for sr in (44100, 48000):
        n = pink(sr * 30, -50.0)
        f, p = noise_psd_min_stats(n, sr)
        est = 10 * np.log10(np.sum(p) * (f[1] - f[0]))
        assert abs(est - -50.0) < 1.5, est


def test_noise_floor_found_under_continuous_speech():
    x = speechlike(15, noise_db=-55.0)
    m = analyze(x, SR)
    assert abs(m["noise_floor_dbfs"] - -55.0) < 4.0
    assert m["snr_estimate_db"] > 20


def test_digital_silence_is_not_counted_as_pause():
    x = speechlike(8)
    x[SR * 3: SR * 4] = 0.0
    m = analyze(x, SR)
    assert m["digital_silence_seconds"] >= 0.9
    assert m["noise_floor_dbfs"] > -90  # not dragged to -inf by the silent second


def test_compressor_bypass_and_reduction():
    x = speechlike(6)
    y0, st0 = compress(x, SR, 0.0)
    assert y0 is x and not st0["active"]
    y, st = compress(x, SR, 1.0)
    assert st["max_gain_reduction_db"] > 1.0
    assert st["max_gain_reduction_db"] <= 8.0 + 1e-6
    assert len(y) == len(x)


def test_compressor_keeps_pause_noise_relative_to_speech():
    x = speechlike(12, noise_db=-60.0)
    m0 = analyze(x, SR)
    y, _ = compress(x, SR, 1.0)
    y = y * 10 ** ((integrated_loudness(x, SR) - integrated_loudness(y, SR)) / 20)  # stage make-up
    m1 = analyze(y, SR, dsp.activity_masks(dsp.frame_power_db(x, SR)[1]))
    rel0 = m0["pause_rms_dbfs"] - m0["speech_level_dbfs"]
    rel1 = m1["pause_rms_dbfs"] - m1["speech_level_dbfs"]
    assert rel1 < rel0 + 1.0, (rel0, rel1)


def test_pure_gain_shows_no_quality_change():
    from enhancer.audio_analyzer import compare

    x44 = speechlike(10, sr=44100, noise_db=-55.0)[:, None]
    import soxr

    y48 = soxr.resample(x44, 44100, SR, quality="VHQ") * 0.5   # resample + -6 dB, nothing else
    c = compare(x44, 44100, y48, SR, with_dnsmos=False)
    assert abs(c["enhanced"]["snr_estimate_db"] - c["original"]["snr_estimate_db"]) < 0.3
    assert abs(c["enhanced"]["hf_ratio_db"] - c["original"]["hf_ratio_db"]) < 0.3


def test_deesser_bypass():
    x = speechlike(4)
    y, st = deess(x, SR, 0.0)
    assert y is x


def test_tonal_eq_bypass_and_bounds():
    # a muffled voice: speech-like signal low-passed at 3 kHz
    x = speechlike(10)
    b, a = ss.butter(4, 3000, fs=SR)
    muffled = ss.lfilter(b, a, x).astype(np.float32)
    eq0 = design_tonal_eq(muffled, SR, 0.0)
    assert apply_tonal_eq(muffled, SR, eq0) is muffled
    eq = design_tonal_eq(muffled, SR, 1.0)
    assert np.all(eq.applied_db <= 6.0 + 1e-9) and np.all(eq.applied_db >= -6.0 - 1e-9)
    assert np.all(eq.applied_db[eq.centers < 300] <= 1e-9)  # nothing below 300 Hz is boosted
    y = apply_tonal_eq(muffled, SR, eq)
    assert len(y) == len(muffled)
    lag, _ = dsp.estimate_lag(muffled, y, 200)
    assert lag == 0


def test_dnsmos_runs_and_ranks_noise():
    from enhancer.audio_analyzer import dnsmos_loudness_matched

    clean = speechlike(12, noise_db=-80)
    noisy = clean + pink(len(clean), -25)
    a, b = dnsmos_loudness_matched(clean, SR), dnsmos_loudness_matched(noisy, SR)
    for s in (a, b):
        assert 1.0 <= s["OVRL"] <= 5.0
    assert a["BAK"] > b["BAK"]
