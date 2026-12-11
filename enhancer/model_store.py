"""Download and load the pretrained models into ``models/``.

* DeepFilterNet3  - official zip from the DeepFilterNet GitHub repo (~8 MB)
* MossFormer2_SE_48K / MossFormer2_SR_48K - ClearerVoice-Studio checkpoints from
  Hugging Face (``alibabasglab/<name>``). Only the inference weights listed in
  ``last_best_checkpoint`` are fetched (the SR repo also ships a 1.6 GB training
  state that inference never reads).
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Optional

from .compat import patch_for_deepfilternet
from .config import MODELS_DIR, setup_environment

DFN_URL = "https://github.com/Rikorose/DeepFilterNet/raw/main/models/DeepFilterNet3.zip"
_lock = threading.Lock()
_cache: dict = {}


def torch_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_summary() -> str:
    import torch

    if torch.cuda.is_available():
        return f"CUDA ({torch.cuda.get_device_name(0)})"
    return f"CPU ({torch.get_num_threads()} threads)"


# --------------------------------------------------------------------------- DeepFilterNet
def deepfilternet_dir() -> Path:
    return MODELS_DIR / "deepfilternet" / "DeepFilterNet3"


def load_deepfilternet(log: Optional[Callable[[str], None]] = None):
    """Return ``(model, df_state)`` for DeepFilterNet3 (downloaded on first use)."""
    setup_environment()
    with _lock:
        if "dfn" in _cache:
            return _cache["dfn"]
        patch_for_deepfilternet()
        from df.enhance import init_df
        from df.utils import download_file

        mdir = deepfilternet_dir()
        if not (mdir / "config.ini").is_file():
            if log:
                log("Downloading DeepFilterNet3 model (~8 MB)...")
            mdir.parent.mkdir(parents=True, exist_ok=True)
            download_file(DFN_URL, str(mdir.parent), extract=True)
        model, df_state, _ = init_df(str(mdir), log_file=None, log_level="WARNING")
        _cache["dfn"] = (model, df_state)
        return _cache["dfn"]


# --------------------------------------------------------------------------- ClearerVoice
def clearvoice_dir(name: str) -> Path:
    return MODELS_DIR / "clearvoice" / name


def ensure_clearvoice_checkpoint(name: str, log: Optional[Callable[[str], None]] = None) -> Path:
    setup_environment()
    from huggingface_hub import hf_hub_download

    d = clearvoice_dir(name)
    manifest = d / "last_best_checkpoint"
    repo = f"alibabasglab/{name}"
    if not manifest.is_file():
        d.mkdir(parents=True, exist_ok=True)
        hf_hub_download(repo, "last_best_checkpoint", local_dir=str(d))
    needed = [ln.strip() for ln in manifest.read_text().splitlines() if ln.strip()]
    for fname in needed:
        if not (d / fname).is_file():
            if log:
                log(f"Downloading {name}/{fname} from Hugging Face (one-time, ~200 MB)...")
            hf_hub_download(repo, fname, local_dir=str(d))
    return d


def load_clearvoice(name: str, log: Optional[Callable[[str], None]] = None):
    """Build an official ClearVoice network class with an absolute checkpoint dir.

    ``ClearVoice(...)`` itself resolves checkpoints relative to the *current working
    directory*; constructing the network classes directly avoids that while using
    exactly the same configs, model code and weight loading.
    Returns the network object (``.model``, ``.device``, ``.args``).
    """
    setup_environment()
    with _lock:
        key = f"cv:{name}"
        if key in _cache:
            return _cache[key]
        ckpt = ensure_clearvoice_checkpoint(name, log)
        import clearvoice.networks as networks
        from clearvoice.network_wrapper import network_wrapper

        nw = network_wrapper()
        nw.model_name = name
        if name == "MossFormer2_SR_48K":
            nw.load_args_sr()
            task = "speech_super_resolution"
        elif name in ("MossFormer2_SE_48K", "FRCRN_SE_16K", "MossFormerGAN_SE_16K"):
            nw.load_args_se()
            task = "speech_enhancement"
        else:
            raise ValueError(f"Unsupported ClearVoice model: {name}")
        args = nw.args
        args.task = task
        args.network = name
        args.checkpoint_dir = str(ckpt)
        if log:
            log(f"Loading {name} on {device_summary()}...")
        net = getattr(networks, f"CLS_{name}")(args)
        _cache[key] = net
        return net
