"""Integration tests with the real models, FFmpeg and video remuxing.

Slow tests (AI restoration on CPU) are marked ``slow``; skip with ``-m "not slow"``.
"""
import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from enhancer import dsp
from enhancer.audio_analyzer import noise_psd_min_stats
from enhancer.noise_reduction import reduce_noise
from enhancer.pipeline import Settings, process
from enhancer.video_processor import verify_remux
from test_dsp import SR, pink, speechlike

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg not installed")


def _noise_db(x):
    f, p = noise_psd_min_stats(dsp.to_mono(x), SR)
    return 10 * np.log10(np.sum(p) * (f[1] - f[0]))


def test_deepfilternet_imports_when_torchaudio_backend_is_gone():
    """Newer torchaudio removed torchaudio.backend.common; the shim must cover it."""
    import sys
    from pathlib import Path

    code = (
        # load torchaudio normally, then make `torchaudio.backend.common` unimportable,
        # as in torchaudio releases that dropped the module
        "import sys, torchaudio, torchaudio.backend as b\n"
        "sys.modules['torchaudio.backend.common'] = None\n"
        "if hasattr(b, 'common'): delattr(b, 'common')\n"
        "from enhancer.compat import patch_for_deepfilternet; patch_for_deepfilternet()\n"
        "from df.enhance import enhance, init_df; print('ok')\n"
    )
    root = Path(__file__).resolve().parent.parent
    proc = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert proc.returncode == 0 and proc.stdout.strip().endswith("ok"), proc.stderr[-800:]


def test_deepfilternet_is_aligned_reduces_noise_and_bypasses():
    # The synthetic sawtooth "voice" is partly treated as noise by a model trained on
    # real speech (on the real test video DFN keeps the voice at correlation 0.99999),
    # so alignment is checked at low strength, where DFN mixes the input spectrum back
    # in and the correlation is meaningful.
    x = speechlike(8, noise_db=-35.0)[:, None]
    assert reduce_noise(x, 0) is x
    y_lo = reduce_noise(x, 25)
    ref = dsp.zero_phase_bandpass(x[:, 0].astype(np.float64), SR, 300, 3000)
    out = dsp.zero_phase_bandpass(y_lo[:, 0].astype(np.float64), SR, 300, 3000)
    lag, corr = dsp.estimate_lag(ref, out, 960)
    assert lag == 0 and corr > 0.8, (lag, corr)
    y = reduce_noise(x, 100)
    assert y.shape == x.shape
    assert _noise_db(y) < _noise_db(x) - 10.0


def test_noise_strength_is_monotonic():
    x = speechlike(6, noise_db=-35.0)[:, None]
    levels = [_noise_db(reduce_noise(x, s)) for s in (25, 50, 75, 100)]
    assert all(a > b for a, b in zip(levels, levels[1:])), levels


def test_pipeline_bypass_is_exact(tmp_path):
    x = speechlike(5)
    src = tmp_path / "in.wav"
    sf.write(src, x, SR, subtype="FLOAT")
    s = Settings(normalize=False, reduce_noise=False, enhance_voice=False, export_mp3=False,
                 analyze_dnsmos=False)
    r = process(src, s, out_root=tmp_path / "out")
    assert r.enhanced.shape == (len(x), 1)
    assert np.max(np.abs(r.enhanced[:, 0] - x)) < 1e-7


def test_video_is_copied_bit_identical_and_in_sync(tmp_path):
    vid = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=4",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=4",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", str(vid)],
                   check=True)
    s = Settings(enhance_voice=False, noise_strength=50, export_mp3=True, export_video=True,
                 analyze_dnsmos=False)
    r = process(vid, s, out_root=tmp_path / "out")
    assert vid.exists()
    chk = verify_remux(vid, r.files["enhanced_video"])
    assert chk["video_packets_identical"]
    assert abs(chk["duration_original_s"] - chk["duration_output_s"]) < 0.05
    assert r.files["enhanced_mp3"].exists()
    assert abs(len(r.enhanced) / SR - len(r.original) / r.original_sr) < 1e-3


@pytest.mark.slow
def test_ai_restoration_keeps_low_band_and_bypasses():
    from enhancer.voice_enhancement import restore_bandwidth

    x = speechlike(4)[:, None]
    y0, info0 = restore_bandwidth(x, 0.0)
    assert y0 is x and not info0["active"]
    y, info = restore_bandwidth(x, 1.0)
    assert y.shape == x.shape
    fc = info["channels"][0]["cutoff_hz"]
    lo_x, _ = dsp.zero_phase_crossover(x[:, 0].astype(np.float64), SR, fc * 0.5)
    lo_y, _ = dsp.zero_phase_crossover(y[:, 0].astype(np.float64), SR, fc * 0.5)
    assert np.max(np.abs(lo_x - lo_y)) < 2e-3  # the voice below the crossover is untouched


@pytest.mark.slow
def test_restoration_does_not_add_hiss_in_pauses():
    from enhancer.voice_enhancement import restore_bandwidth

    x = speechlike(6, noise_db=-70.0)
    t = np.arange(len(x)) / SR
    gap = (t > 2.0) & (t < 3.0)
    x[gap] = pink(int(gap.sum()), -70.0)  # one second of pure low-level noise
    y, _ = restore_bandwidth(x[:, None], 1.0)
    hp = lambda s: dsp.zero_phase_highpass(s.astype(np.float64), SR, 8000, 4)  # noqa: E731
    before = dsp.rms_db(hp(x)[gap])
    after = dsp.rms_db(hp(y[:, 0])[gap])
    assert after < before + 3.0, (before, after)
