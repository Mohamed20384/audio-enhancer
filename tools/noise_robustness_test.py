"""Check Reduce Noise on real speech: add realistic noise to a COPY of a clean
recording, denoise it, and score against the clean original.

Noise types: fan (spectrally shaped steady noise), traffic (rumbling, slowly
modulated low-frequency noise) and keyboard (random short broadband clicks).
Metrics: SI-SDR against the clean reference (dB, higher is better) and DNSMOS
on loudness-matched copies. The source file is never modified.

    .\\.venv\\Scripts\\python.exe tools\\noise_robustness_test.py "C:\\path\\clean_voice.mp4"
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.signal as ss
import soxr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from enhancer import dsp  # noqa: E402
from enhancer.audio_analyzer import dnsmos_loudness_matched  # noqa: E402
from enhancer.audio_loader import load_audio, write_wav  # noqa: E402
from enhancer.config import OUTPUTS_DIR, PROCESSING_SR as SR  # noqa: E402
from enhancer.noise_reduction import reduce_noise  # noqa: E402

rng = np.random.default_rng(7)


def fan(n):
    x = ss.lfilter([1.0], [1, -0.95], rng.standard_normal(n))       # reddish
    b, a = ss.butter(2, [120, 6000], "bandpass", fs=SR)
    x = ss.lfilter(b, a, x)
    t = np.arange(n) / SR
    x += 0.3 * np.std(x) * np.sin(2 * np.pi * 100 * t)               # motor hum line
    return x


def traffic(n):
    x = ss.lfilter([1.0], [1, -0.995], rng.standard_normal(n))      # brown rumble
    b, a = ss.butter(2, 400, fs=SR)
    x = ss.lfilter(b, a, x)
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 0.08 * np.arange(n) / SR + 1.0)  # passing cars
    return x * env


def keyboard(n):
    x = np.zeros(n)
    for start in np.sort(rng.integers(0, n - SR // 50, size=int(n / SR * 6))):  # ~6 keys per second
        L = int(SR * rng.uniform(0.004, 0.012))
        click = rng.standard_normal(L) * np.exp(-np.linspace(0, 6, L))
        x[start:start + L] += click * rng.uniform(0.5, 1.0)
    return dsp.zero_phase_highpass(x, SR, 1500, 2)


def mix(clean, noise, snr_db):
    s = np.mean(clean ** 2)
    noise = noise / np.sqrt(np.mean(noise ** 2)) * np.sqrt(s / 10 ** (snr_db / 10))
    return clean + noise


def si_sdr(est, ref):
    ref = ref - ref.mean()
    est = est - est.mean()
    a = np.dot(est, ref) / np.dot(ref, ref)
    t = a * ref
    return 10 * np.log10(np.sum(t ** 2) / np.sum((est - t) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--snr", type=float, nargs="*", default=[10.0, 0.0])
    a = ap.parse_args()
    audio, sr, _ = load_audio(a.input)
    clean = dsp.to_mono(audio).astype(np.float64)
    if sr != SR:
        clean = soxr.resample(clean, sr, SR, quality="VHQ")
    clean = clean[: int(a.seconds * SR)]
    out = OUTPUTS_DIR / "noise_test"
    out.mkdir(parents=True, exist_ok=True)
    n = len(clean)
    noise = {"fan": fan(n), "traffic": traffic(n), "keyboard": keyboard(n)}
    noise["fan+traffic+keyboard"] = (noise["fan"] / np.std(noise["fan"]) + noise["traffic"] / np.std(noise["traffic"])
                                     + 0.7 * noise["keyboard"] / np.std(noise["keyboard"]))
    methods = [("DeepFilterNet3 70%", "deepfilternet3", 70), ("DeepFilterNet3 100%", "deepfilternet3", 100),
               ("MossFormer2 SE 100%", "mossformer2_se_48k", 100)]
    rows = []
    for name, nz in noise.items():
        for snr in a.snr:
            noisy = mix(clean, nz, snr)
            tag = f"{name.replace('+', '_')}_snr{snr:+.0f}"
            write_wav(out / f"{tag}_noisy.wav", noisy, SR, "FLOAT")
            d0 = dnsmos_loudness_matched(noisy, SR)
            rows.append((name, snr, "noisy input", si_sdr(noisy, clean), d0["SIG"], d0["BAK"], d0["OVRL"], None))
            for label, model, strength in methods:
                t = time.perf_counter()
                y = reduce_noise(noisy[:, None].astype(np.float32), strength, model)[:, 0].astype(np.float64)
                dt = time.perf_counter() - t
                write_wav(out / f"{tag}_{model}_{strength}.wav", y, SR, "FLOAT")
                d = dnsmos_loudness_matched(y, SR)
                rows.append((name, snr, label, si_sdr(y, clean), d["SIG"], d["BAK"], d["OVRL"], dt))
                print(f"{name:22s} {snr:+5.0f} dB  {label:22s} SI-SDR {rows[-1][3]:6.2f}  OVRL {d['OVRL']:.2f}", flush=True)
    dc = dnsmos_loudness_matched(clean, SR)
    lines = [f"Clean reference: DNSMOS SIG {dc['SIG']:.2f}, BAK {dc['BAK']:.2f}, OVRL {dc['OVRL']:.2f} "
             f"({a.seconds:.0f} s of {Path(a.input).name})", "",
             "| Noise | Input SNR | Version | SI-SDR dB | DNSMOS SIG | BAK | OVRL | Time s |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r[0]} | {r[1]:+.0f} dB | {r[2]} | {r[3]:.2f} | {r[4]:.2f} | {r[5]:.2f} | {r[6]:.2f} | "
                     f"{'' if r[7] is None else f'{r[7]:.1f}'} |")
    md = "\n".join(lines)
    (out / "results.md").write_text(md + "\n", encoding="utf-8")
    print("\n" + md + f"\n\nSaved in {out}")


if __name__ == "__main__":
    main()
