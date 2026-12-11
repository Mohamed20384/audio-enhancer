"""Project paths, constants and environment setup.

Everything (model weights, Hugging Face / Torch caches, uploads, outputs) is kept
inside the project folder so nothing large lands on the system drive.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
UPLOADS_DIR = ROOT / "uploads"
OUTPUTS_DIR = ROOT / "outputs"
CACHE_DIR = ROOT / ".cache"

# All AI models used here (DeepFilterNet3, MossFormer2 SE/SR 48K) run at 48 kHz,
# so the pipeline resamples exactly once to this rate and stays there.
PROCESSING_SR = 48000

AUDIO_EXTENSIONS = ["wav", "mp3", "m4a", "flac", "ogg", "opus", "aac", "wma", "aiff", "aif", "wv"]
VIDEO_EXTENSIONS = ["mp4", "mov", "mkv", "avi", "webm", "m4v", "wmv", "flv", "ts", "mts"]

_ENV_READY = False


def setup_environment() -> None:
    """Point model caches at the project folder and create the working dirs."""
    global _ENV_READY
    if _ENV_READY:
        return
    os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(CACHE_DIR / "numba"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    for d in (MODELS_DIR, UPLOADS_DIR, OUTPUTS_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    _ENV_READY = True
