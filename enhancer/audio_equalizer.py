"""Adaptive voice EQ (tonal-balance correction).

Instead of a fixed "radio voice" EQ, we measure the long-term average spectrum
(LTAS) of the *speech* frames, compare it with a reference speech spectrum and
apply a bounded, smoothed correction:

* a recording that is boxy/muddy gets a cut where it has excess (e.g. 300-600 Hz),
* a muffled recording gets presence/air back, but only where real signal exists
  (no boosting of empty bands or of the noise floor),
* nothing below 300 Hz is ever boosted (only excess boom is cut).

The correction is realised as a single linear-phase FIR with its delay removed
(zero time shift), plus a gentle zero-phase 65 Hz high-pass for rumble.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator

from . import dsp

# Reference speech spectrum, 1/3-octave levels relative to the 1 kHz band. It
# follows the shape of published long-term average speech spectra (e.g. Byrne et
# al., 1994, JASA 96(4)) with a slightly brighter top end typical of
# well-recorded voice-over.
_TARGET_NOMINAL = {
    100: 1.0, 125: 4.0, 160: 5.0, 200: 6.0, 250: 6.5, 315: 6.5, 400: 6.5, 500: 6.0,
    630: 5.0, 800: 2.5, 1000: 0.0, 1250: -1.0, 1600: -2.0, 2000: -3.5, 2500: -4.5,
    3150: -5.5, 4000: -6.5, 5000: -8.0, 6300: -9.0, 8000: -10.5, 10000: -12.0,
    12500: -14.0, 16000: -17.0,
}
HPF_HZ = 65.0
MAX_BOOST_DB = 6.0
MAX_CUT_DB = 6.0
MAX_LOW_CUT_DB = 4.0
NO_BOOST_BELOW_HZ = 300.0


def target_curve(centers: np.ndarray) -> np.ndarray:
    nf = np.array(sorted(_TARGET_NOMINAL))
    nv = np.array([_TARGET_NOMINAL[k] for k in nf])
    return np.interp(np.log2(centers), np.log2(nf), nv)


@dataclass
class TonalEQ:
    centers: np.ndarray
    measured_db: np.ndarray        # measured band levels (aligned to target)
    target_db: np.ndarray
    correction_db: np.ndarray      # full correction before intensity scaling
    applied_db: np.ndarray         # correction * amount
    amount: float
    hpf_hz: float
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "centers_hz": np.round(self.centers, 1).tolist(),
            "measured_db": np.round(self.measured_db, 2).tolist(),
            "target_db": np.round(self.target_db, 2).tolist(),
            "correction_db": np.round(self.correction_db, 2).tolist(),
            "applied_db": np.round(self.applied_db, 2).tolist(),
            "amount": self.amount, "hpf_hz": self.hpf_hz, "notes": self.notes,
        }


def design_tonal_eq(x_mono: np.ndarray, sr: int, amount: float,
                    noise_psd: tuple[np.ndarray, np.ndarray] | None = None) -> TonalEQ:
    """Measure speech LTAS and derive a bounded correction toward the target."""
    centers = dsp.third_octave_centers(100.0, min(16000.0, sr / 2 * 0.9))
    _, pdb = dsp.frame_power_db(x_mono, sr)
    masks = dsp.activity_masks(pdb)
    smask = dsp.frames_to_samples(masks["speech"], sr, len(x_mono))
    f, p = dsp.ltas(x_mono, sr, smask)
    meas = dsp.band_levels(f, p, centers)
    target = target_curve(centers)
    notes = []

    # A single voice's 1/3-octave spectrum has ripple from its pitch harmonics (e.g.
    # a dip between the 1st and 2nd harmonic of a male voice near 200 Hz). That is
    # not a recording defect, so compare a 3-band power-smoothed spectrum instead.
    lin = 10 ** (np.nan_to_num(meas, nan=-200.0) / 10)
    lp = np.concatenate([[lin[0]], lin, [lin[-1]]])
    smooth = dsp.db((lp[:-2] + lp[1:-1] + lp[2:]) / 3)
    smooth[~np.isfinite(meas)] = np.nan
    fit = (centers >= 400) & (centers <= 4000) & np.isfinite(smooth)
    offset = float(np.mean(target[fit] - smooth[fit])) if fit.any() else 0.0
    aligned = meas + offset
    corr = target - (smooth + offset)
    corr[~np.isfinite(corr)] = 0.0

    # never boost bands with (almost) no content, or bands buried in noise
    empty = aligned < (np.nanmax(aligned) - 55.0)
    if noise_psd is not None:
        nl = dsp.band_levels(noise_psd[0], noise_psd[1], centers) + offset
        empty |= (aligned - nl) < 12.0
    blocked = empty & (corr > 0)
    if blocked.any():
        notes.append("no boost where the recording has no usable signal: "
                     + ", ".join(f"{c:.0f} Hz" for c in centers[blocked]))
    corr[blocked] = 0.0

    low = centers < NO_BOOST_BELOW_HZ   # cut excess bass/boom, never add it
    corr[low] = np.clip(np.minimum(corr[low], 0.0), -MAX_LOW_CUT_DB, 0.0)

    padded = np.concatenate([[corr[0]], corr, [corr[-1]]])
    corr = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
    corr = np.clip(corr, -MAX_CUT_DB, MAX_BOOST_DB)
    # re-apply the hard rules after smoothing (smoothing spreads neighbours' boosts)
    corr[low] = np.clip(corr[low], -MAX_LOW_CUT_DB, 0.0)
    corr[blocked] = np.minimum(corr[blocked], 0.0)
    amount = float(np.clip(amount, 0.0, 1.0))
    return TonalEQ(centers, aligned, target, corr, corr * amount, amount, HPF_HZ, notes)


def apply_tonal_eq(audio: np.ndarray, sr: int, eq: TonalEQ) -> np.ndarray:
    """Apply the designed correction (linear-phase FIR, no delay) and the HPF."""
    if eq.amount <= 0:
        return audio
    y = dsp.zero_phase_highpass(audio.astype(np.float64), sr, eq.hpf_hz, order=2)
    if np.max(np.abs(eq.applied_db)) < 0.05:
        return y.astype(np.float32)
    logc = np.log2(eq.centers)
    interp = PchipInterpolator(logc, eq.applied_db, extrapolate=False)
    freqs = np.geomspace(20.0, sr / 2 - 1, 512)
    g = interp(np.log2(np.clip(freqs, eq.centers[0], eq.centers[-1])))
    numtaps = int(round(4095 * sr / 48000)) | 1
    h = dsp.fir_from_db_curve(freqs, g, sr, numtaps=numtaps)
    return dsp.apply_fir_zero_phase(y, h).astype(np.float32)
