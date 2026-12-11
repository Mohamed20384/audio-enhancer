"""Pre-download every model into ./models (about 640 MB in total).

    .\\.venv\\Scripts\\python.exe -m enhancer.download_models
"""
from __future__ import annotations

from .config import setup_environment
from .dnsmos import _model_paths
from .model_store import deepfilternet_dir, ensure_clearvoice_checkpoint, load_deepfilternet


def main() -> None:
    setup_environment()
    load_deepfilternet(print)
    print("DeepFilterNet3:", deepfilternet_dir())
    for name in ("MossFormer2_SR_48K", "MossFormer2_SE_48K"):
        print(f"{name}:", ensure_clearvoice_checkpoint(name, print))
    print("DNSMOS:", *_model_paths())


if __name__ == "__main__":
    main()
