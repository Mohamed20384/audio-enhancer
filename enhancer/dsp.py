"""Shared signal-processing helpers.

Conventions: audio arrays are ``float32``/``float64`` shaped ``[samples, channels]``
unless a function says it takes mono ``[samples]``. Every filter here is either
zero-phase (forward-backward IIR) or linear-phase FIR with its delay removed, so
no stage shifts the audio in time and blending stages can never comb-filter.
"""
from __future__ import annotations

import numpy as np
import scipy.signal as ss
from numba import njit

EPS = 1e-12
SILENCE_DB = -100.0  # frames below this are digital silence (e.g. hard edit cuts)


def as_2d(x: np.ndarray) -> np.ndarray:
    return x[:, None] if x.ndim == 1 else x


def to_mono(x: np.ndarray) -> np.ndarray:
    return x if x.ndim == 1 else x.mean(axis=1)


def db(power: np.ndarray | float) -> np.ndarray | float:
    return 10.0 * np.log10(np.maximum(power, EPS))


def rms_db(x: np.ndarray) -> float:
    return float(db(np.mean(np.square(x, dtype=np.float64))))


# --------------------------------------------------------------------------- frames / VAD
def frame_power_db(x_mono: np.ndarray, sr: int, frame_s: float = 0.02, hop_s: float = 0.01):
    """Per-frame mean power in dBFS. Returns (frame_times_s, power_db)."""
    frame = max(16, int(round(frame_s * sr)))
    hop = max(1, int(round(hop_s * sr)))
    if len(x_mono) < frame:
        x_mono = np.pad(x_mono, (0, frame - len(x_mono)))
    n = 1 + (len(x_mono) - frame) // hop
    csum = np.concatenate([[0.0], np.cumsum(np.square(x_mono, dtype=np.float64))])
    starts = np.arange(n) * hop
    power = (csum[starts + frame] - csum[starts]) / frame
    return (starts + frame / 2) / sr, db(power)


def activity_masks(power_db: np.ndarray) -> dict:
    """Energy-based speech / pause classification of frames.

    Thresholds adapt to the recording: ``floor`` is the 10th percentile and
    ``peak`` the 95th percentile of non-silent frames. Digital silence (hard cuts)
    is neither speech nor pause, so it never fakes a perfect noise floor.
    """
    valid = power_db > SILENCE_DB
    if valid.sum() < 10:
        z = np.zeros_like(valid)
        return {"valid": valid, "speech": z, "pause": z, "speech_thr_db": None, "pause_thr_db": None}
    floor = float(np.percentile(power_db[valid], 10))
    peak = float(np.percentile(power_db[valid], 95))
    speech_thr = max(floor + 0.35 * (peak - floor), peak - 30.0)
    pause_thr = min(floor + 6.0, speech_thr - 12.0)
    speech = valid & (power_db >= speech_thr)
    pause = valid & (power_db <= pause_thr)
    # keep only pauses that sit in runs of >= 6 frames (60 ms) and are not
    # directly next to speech (avoids counting word endings as "noise")
    near_speech = np.convolve(speech.astype(float), np.ones(9), mode="same") > 0
    pause &= ~near_speech
    pause = _min_run(pause, 6)
    return {"valid": valid, "speech": speech, "pause": pause,
            "speech_thr_db": speech_thr, "pause_thr_db": pause_thr}


def _min_run(mask: np.ndarray, min_len: int) -> np.ndarray:
    out = np.zeros_like(mask)
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if e - s >= min_len:
            out[s:e] = True
    return out


def frames_to_samples(mask: np.ndarray, sr: int, n_samples: int, hop_s: float = 0.01,
                      frame_s: float = 0.02) -> np.ndarray:
    """Expand a frame mask into a boolean sample mask."""
    hop = int(round(hop_s * sr))
    frame = int(round(frame_s * sr))
    out = np.zeros(n_samples, dtype=bool)
    for i in np.where(mask)[0]:
        out[i * hop: min(n_samples, i * hop + frame)] = True
    return out


# --------------------------------------------------------------------------- spectra
def third_octave_centers(fmin: float = 63.0, fmax: float = 16000.0) -> np.ndarray:
    k = np.arange(-30, 20)
    c = 1000.0 * 2.0 ** (k / 3.0)
    return c[(c >= fmin * 0.99) & (c <= fmax * 1.01)]


def ltas(x_mono: np.ndarray, sr: int, sample_mask: np.ndarray | None = None, nperseg: int = 4096):
    """Long-term average spectrum (Welch) over the masked samples. Returns (f, psd)."""
    if sample_mask is not None and sample_mask.sum() > nperseg * 4:
        x_mono = x_mono[sample_mask]
    nperseg = min(nperseg, max(256, len(x_mono)))
    f, p = ss.welch(x_mono, sr, nperseg=nperseg, noverlap=nperseg // 2)
    return f, p


def band_levels(f: np.ndarray, psd: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Integrate a PSD into 1/3-octave band levels (dB)."""
    out = np.empty(len(centers))
    df = f[1] - f[0]
    for i, c in enumerate(centers):
        lo, hi = c / 2 ** (1 / 6), c * 2 ** (1 / 6)
        sel = (f >= lo) & (f < hi)
        out[i] = db(np.sum(psd[sel]) * df) if sel.any() else np.nan
    return out


def smooth_log_spectrum(f: np.ndarray, psd_db: np.ndarray, fraction: float = 6.0) -> np.ndarray:
    """1/fraction-octave smoothing of a dB spectrum (power-domain average)."""
    lin = 10 ** (psd_db / 10)
    out = np.empty_like(psd_db)
    for i, fc in enumerate(f):
        if fc <= 0:
            out[i] = psd_db[i]
            continue
        lo, hi = fc * 2 ** (-0.5 / fraction), fc * 2 ** (0.5 / fraction)
        sel = (f >= lo) & (f <= hi)
        out[i] = db(np.mean(lin[sel]))
    return out


# --------------------------------------------------------------------------- filters
def zero_phase_crossover(x: np.ndarray, sr: int, fc: float, order: int = 4):
    """Split into (low, high) with ``low + high == x`` exactly.

    The high band is a forward-backward Butterworth high-pass (zero phase); the low
    band is the exact complement, so recombining with unchanged gains is lossless.
    """
    sos = ss.butter(order, fc, btype="highpass", fs=sr, output="sos")
    high = ss.sosfiltfilt(sos, x, axis=0)
    return x - high, high


def zero_phase_highpass(x: np.ndarray, sr: int, fc: float, order: int = 2) -> np.ndarray:
    sos = ss.butter(order, fc, btype="highpass", fs=sr, output="sos")
    return ss.sosfiltfilt(sos, x, axis=0)


def zero_phase_bandpass(x: np.ndarray, sr: int, lo: float, hi: float, order: int = 4) -> np.ndarray:
    sos = ss.butter(order, [lo, min(hi, sr / 2 * 0.98)], btype="bandpass", fs=sr, output="sos")
    return ss.sosfiltfilt(sos, x, axis=0)


def fir_from_db_curve(freqs: np.ndarray, gains_db: np.ndarray, sr: int, numtaps: int = 4095) -> np.ndarray:
    """Linear-phase FIR whose magnitude follows ``gains_db`` at ``freqs`` (Hz)."""
    if numtaps % 2 == 0:
        numtaps += 1
    nyq = sr / 2
    f = np.concatenate([[0.0], np.clip(freqs, 1.0, nyq - 1.0), [nyq]])
    g = np.concatenate([[gains_db[0]], gains_db, [gains_db[-1]]])
    order = np.argsort(f)
    f, g = f[order], g[order]
    f, idx = np.unique(f, return_index=True)
    g = g[idx]
    return ss.firwin2(numtaps, f, 10 ** (g / 20), fs=sr, window="blackman")


def apply_fir_zero_phase(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Convolve with a linear-phase FIR and remove its group delay (no time shift)."""
    d = (len(h) - 1) // 2
    x2 = as_2d(x)
    y = np.stack([ss.oaconvolve(x2[:, c], h, mode="full")[d: d + len(x2)] for c in range(x2.shape[1])], axis=1)
    return y if x.ndim == 2 else y[:, 0]


# --------------------------------------------------------------------------- envelopes
def one_pole_coef(tau_s: float, sr: int) -> float:
    return float(np.exp(-1.0 / max(1.0, tau_s * sr)))


def power_envelope(x_mono: np.ndarray, sr: int, tau_s: float) -> np.ndarray:
    """Smoothed power (one-pole lowpass of x^2)."""
    a = one_pole_coef(tau_s, sr)
    return ss.lfilter([1 - a], [1, -a], np.square(x_mono, dtype=np.float64))


@njit(cache=True)
def smooth_gain_db(target_db, att_coef, rel_coef):
    """Attack/release smoothing of a gain curve in dB (gain <= 0 means reduction)."""
    out = np.empty_like(target_db)
    g = 0.0
    for i in range(target_db.shape[0]):
        t = target_db[i]
        if t < g:
            g = att_coef * g + (1.0 - att_coef) * t
        else:
            g = rel_coef * g + (1.0 - rel_coef) * t
        out[i] = g
    return out


# --------------------------------------------------------------------------- alignment
def estimate_lag(reference: np.ndarray, other: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Lag (samples) that best aligns ``other`` to ``reference``; positive = other is late."""
    n = min(len(reference), len(other))
    a = reference[:n] - reference[:n].mean()
    b = other[:n] - other[:n].mean()
    c = ss.correlate(b, a, mode="full", method="fft")
    mid = n - 1
    seg = c[mid - max_lag: mid + max_lag + 1]
    k = int(np.argmax(np.abs(seg)))
    corr = float(seg[k] / (np.linalg.norm(a) * np.linalg.norm(b) + EPS))
    return k - max_lag, corr


def shift(x: np.ndarray, lag: int) -> np.ndarray:
    """Advance ``x`` by ``lag`` samples (positive lag = x was late), keeping length."""
    if lag == 0:
        return x
    out = np.zeros_like(x)
    if lag > 0:
        out[: len(x) - lag] = x[lag:]
    else:
        out[-lag:] = x[: len(x) + lag]
    return out


def loudest_excerpt(x_mono: np.ndarray, sr: int, seconds: float = 12.0) -> slice:
    """Slice of the most energetic ``seconds`` (used to keep correlation cheap)."""
    n = int(seconds * sr)
    if len(x_mono) <= n:
        return slice(0, len(x_mono))
    hop = sr // 2
    csum = np.concatenate([[0.0], np.cumsum(np.square(x_mono, dtype=np.float64))])
    starts = np.arange(0, len(x_mono) - n, hop)
    e = csum[starts + n] - csum[starts]
    s = int(starts[int(np.argmax(e))])
    return slice(s, s + n)


def overlap_add_windows(n_samples: int, win: int, overlap: int):
    """Yield (start, end, fade_in, fade_out) for raised-cosine overlap-add segmentation.

    Consecutive windows overlap by ``overlap`` samples and their fades sum to one.
    """
    if n_samples <= win:
        yield 0, n_samples, 0, 0
        return
    hop = win - overlap
    start = 0
    while True:
        end = min(start + win, n_samples)
        first = start == 0
        last = end == n_samples
        yield start, end, 0 if first else overlap, 0 if last else overlap
        if last:
            break
        start += hop  # next window starts inside this one's fade-out region


def raised_cosine(n: int) -> np.ndarray:
    if n <= 0:
        return np.zeros(0)
    t = (np.arange(n) + 0.5) / n
    return 0.5 - 0.5 * np.cos(np.pi * t)  # 0 -> 1, sums to 1 with its reverse
