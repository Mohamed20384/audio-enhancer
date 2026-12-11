"""DNSMOS P.835 - non-intrusive (reference-free) speech quality estimation.

Port of Microsoft's official ``DNSMOS/dnsmos_local.py`` (DNS-Challenge repo):
same ONNX models, 9.01 s windows with 1 s hop at 16 kHz, same polynomial
calibration. Scores are on a 1-5 MOS scale:

* SIG  - speech signal quality (distortion, naturalness)
* BAK  - background noise intrusiveness (higher = cleaner)
* OVRL - overall quality
* P808 - overall quality from the P.808 model

Limitation: the models run at 16 kHz, so they cannot "see" anything above 8 kHz.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from .config import MODELS_DIR

URL = "https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/"
SR = 16000
INPUT_LENGTH = 9.01
_lock = threading.Lock()
_sessions: dict = {}


def _model_paths() -> tuple[Path, Path]:
    d = MODELS_DIR / "dnsmos"
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in ("sig_bak_ovr.onnx", "model_v8.onnx"):
        p = d / name
        if not p.is_file():
            import urllib.request

            urllib.request.urlretrieve(URL + name, str(p))
        paths.append(p)
    return paths[0], paths[1]


def _get_sessions():
    with _lock:
        if not _sessions:
            import onnxruntime as ort

            primary, p808 = _model_paths()
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            _sessions["primary"] = ort.InferenceSession(str(primary), opts, providers=["CPUExecutionProvider"])
            _sessions["p808"] = ort.InferenceSession(str(p808), opts, providers=["CPUExecutionProvider"])
        return _sessions["primary"], _sessions["p808"]


def _polyfit(sig, bak, ovr):
    p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
    p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
    p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
    return p_sig(sig), p_bak(bak), p_ovr(ovr)


def _melspec(audio: np.ndarray) -> np.ndarray:
    import librosa

    mel = librosa.feature.melspectrogram(y=audio, sr=SR, n_fft=321, hop_length=160, n_mels=120)
    return ((librosa.power_to_db(mel, ref=np.max) + 40) / 40).T


def score(audio_16k_mono: np.ndarray) -> dict:
    """Score a 16 kHz mono float signal. Returns SIG, BAK, OVRL, P808 (means over windows)."""
    primary, p808 = _get_sessions()
    audio = np.asarray(audio_16k_mono, dtype=np.float64)
    if len(audio) < SR:
        raise ValueError("DNSMOS needs at least 1 s of audio")
    len_samples = int(INPUT_LENGTH * SR)
    while len(audio) < len_samples:
        audio = np.append(audio, audio)
    num_hops = int(np.floor(len(audio) / SR) - INPUT_LENGTH) + 1
    sig, bak, ovr, p8 = [], [], [], []
    for idx in range(num_hops):
        seg = audio[int(idx * SR): int((idx + INPUT_LENGTH) * SR)]
        if len(seg) < len_samples:
            continue
        x = seg.astype("float32")[np.newaxis, :]
        p808_in = _melspec(seg[:-160]).astype("float32")[np.newaxis, :, :]
        p8.append(float(p808.run(None, {"input_1": p808_in})[0][0][0]))
        s_raw, b_raw, o_raw = primary.run(None, {"input_1": x})[0][0]
        s, b, o = _polyfit(s_raw, b_raw, o_raw)
        sig.append(s), bak.append(b), ovr.append(o)
    return {
        "SIG": round(float(np.mean(sig)), 3),
        "BAK": round(float(np.mean(bak)), 3),
        "OVRL": round(float(np.mean(ovr)), 3),
        "P808": round(float(np.mean(p8)), 3),
        "windows": len(sig),
    }
