"""Compatibility fixes for third-party packages.

DeepFilterNet 0.5.6 (the latest release) does
``from torchaudio.backend.common import AudioMetaData`` at import time. That
module path is deprecated in torchaudio 2.x and gone in newer releases, which
breaks ``import df``. We only use DeepFilterNet's in-memory ``enhance()`` (no
torchaudio file I/O), so providing the symbol is enough.

DeepFilterNet also shells out to ``git`` to log a commit hash, which prints
"fatal: not a git repository" on every model load; we silence that.
"""
from __future__ import annotations

import sys
import types
import warnings

_PATCHED = False


def patch_for_deepfilternet() -> None:
    global _PATCHED
    if _PATCHED:
        return
    warnings.filterwarnings("ignore", message=r".*torchaudio\.backend\.common.*")
    warnings.filterwarnings("ignore", message=r".*AudioMetaData.*")
    try:
        import torchaudio.backend.common  # noqa: F401
    except Exception:
        import torchaudio

        meta = getattr(torchaudio, "AudioMetaData", None)
        if meta is None:
            class AudioMetaData:  # minimal stand-in, never instantiated by our code path
                pass

            meta = AudioMetaData
        backend = sys.modules.get("torchaudio.backend") or types.ModuleType("torchaudio.backend")
        common = types.ModuleType("torchaudio.backend.common")
        common.AudioMetaData = meta
        backend.common = common
        sys.modules["torchaudio.backend"] = backend
        sys.modules["torchaudio.backend.common"] = common

    try:
        import df.logger as dfl
        import df.utils as dfu

        # df.logger binds these names at import time, so patch both modules.
        for mod in (dfu, dfl):
            for name in ("get_git_root", "get_commit_hash", "get_branch_name"):
                if hasattr(mod, name):
                    setattr(mod, name, lambda: None)
    except Exception:
        pass
    _PATCHED = True
