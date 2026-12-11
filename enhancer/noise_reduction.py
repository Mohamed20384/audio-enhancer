"""AI noise reduction.

Default model: **DeepFilterNet3** (Schröter et al., 2023). Full-band 48 kHz,
low-latency deep filtering. It runs ~25x faster than real time on a laptop CPU
and preserves speech timbre well. Strength is controlled with DeepFilterNet's
own ``atten_lim_db`` (the network's output spectrum is mixed with the noisy
spectrum *inside* the same STFT, so there is no phase/comb-filter risk).

Optional model: **MossFormer2_SE_48K** (ClearerVoice-Studio). A larger
transformer mask model. It suppresses non-stationary noise harder but is several
times slower on CPU. Strength is a time-aligned wet/dry mix (alignment verified
by cross-correlation before mixing).
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from . import dsp
from .compat import patch_for_deepfilternet
from .config import PROCESSING_SR
from .model_store import load_clearvoice, load_deepfilternet

MODELS = {
    "deepfilternet3": "DeepFilterNet3 (fast, natural - recommended)",
    "mossformer2_se_48k": "MossFormer2 SE 48K (stronger, slow on CPU)",
}

# strength % -> maximum attenuation in dB (100 % = unlimited, i.e. full model output)
_STRENGTH = [0, 25, 50, 75, 100]
_ATTEN_DB = [0, 10, 18, 30, 100]


def strength_to_atten_db(strength: float) -> Optional[float]:
    s = float(np.clip(strength, 0, 100))
    if s >= 99.5:
        return None
    return float(np.interp(s, _STRENGTH, _ATTEN_DB))


def _deepfilternet(audio: np.ndarray, strength: float, log: Optional[Callable] = None,
                   progress: Optional[Callable[[float], None]] = None) -> np.ndarray:
    import torch

    patch_for_deepfilternet()  # must run before the first `import df` (torchaudio shim)
    from df.enhance import enhance

    model, df_state = load_deepfilternet(log)
    atten = strength_to_atten_db(strength)
    x = torch.from_numpy(np.ascontiguousarray(audio.T, dtype=np.float32))  # [C, T]
    n = x.shape[1]
    sr = PROCESSING_SR
    win, overlap = 60 * sr, 2 * sr  # chunk long files; RNN state re-warms inside the crossfade
    out = np.zeros((x.shape[0], n), dtype=np.float32)
    segments = list(dsp.overlap_add_windows(n, win, overlap))
    for i, (s, e, fin, fout) in enumerate(segments):
        y = enhance(model, df_state, x[:, s:e].contiguous(), pad=True, atten_lim_db=atten).numpy()
        w = np.ones(e - s, dtype=np.float32)
        if fin:
            w[:fin] = dsp.raised_cosine(fin)
        if fout:
            w[-fout:] = dsp.raised_cosine(fout)[::-1]
        out[:, s:e] += y[:, : e - s] * w
        if progress:
            progress((i + 1) / len(segments))
    return out.T


def _mossformer2(audio: np.ndarray, strength: float, log: Optional[Callable] = None,
                 progress: Optional[Callable[[float], None]] = None) -> np.ndarray:
    import torch
    from clearvoice.utils.decode import decode_one_audio

    net = load_clearvoice("MossFormer2_SE_48K", log)
    k = float(np.clip(strength, 0, 100)) / 100.0
    n, c = audio.shape
    out = np.empty_like(audio)
    for ch in range(c):
        x = audio[:, ch].astype(np.float32)
        with torch.inference_mode():
            y = np.asarray(decode_one_audio(net.model, net.device, x[None, :], net.args), dtype=np.float32)
        y = y.reshape(-1)
        y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
        # verify alignment before mixing (a wrong offset would comb-filter the blend)
        exc = dsp.loudest_excerpt(x, PROCESSING_SR)
        lag, corr = dsp.estimate_lag(x[exc], y[exc], max_lag=480)
        if lag != 0 and abs(corr) > 0.5:
            y = dsp.shift(y, lag)
        out[:, ch] = x + k * (y - x)
        if progress:
            progress((ch + 1) / c)
    return out


def reduce_noise(audio: np.ndarray, strength: float, model: str = "deepfilternet3",
                 log: Optional[Callable] = None,
                 progress: Optional[Callable[[float], None]] = None) -> np.ndarray:
    """Denoise ``[samples, channels]`` float32 audio at 48 kHz. Strength 0-100 %."""
    if strength <= 0:
        return audio
    if model == "deepfilternet3":
        return _deepfilternet(audio, strength, log, progress)
    if model == "mossformer2_se_48k":
        return _mossformer2(audio, strength, log, progress)
    raise ValueError(f"Unknown noise model '{model}'. Choose from {list(MODELS)}")
