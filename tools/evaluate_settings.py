"""Run several settings on one file and tabulate the level-independent measures.

All variants run in one process with a shared cache, so the slow AI restoration
is computed once per noise-reduction setting. Every variant is also written to
its own job folder (``outputs/<prefix>_<variant>``) for listening.

    .\\.venv\\Scripts\\python.exe tools\\evaluate_settings.py "C:\\path\\video.mp4"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from enhancer.config import OUTPUTS_DIR  # noqa: E402
from enhancer.pipeline import Settings, process  # noqa: E402
from enhancer.report import metric_table  # noqa: E402

VARIANTS = {
    "normalize_only": dict(reduce_noise=False, enhance_voice=False),
    "denoise_70": dict(noise_strength=70, enhance_voice=False),
    "denoise_100": dict(noise_strength=100, enhance_voice=False),
    "voice50_no_ai": dict(noise_strength=70, enhance_intensity=50, ai_restoration=False),
    "voice25_ai": dict(noise_strength=70, enhance_intensity=25),
    "voice50_ai": dict(noise_strength=70, enhance_intensity=50),
    "voice75_ai": dict(noise_strength=70, enhance_intensity=75),
    "voice100_ai": dict(noise_strength=70, enhance_intensity=100),
}
KEYS = ["dnsmos_SIG", "dnsmos_BAK", "dnsmos_OVRL", "dnsmos_P808", "snr_estimate_db", "pause_rel_speech_db",
        "low_mid_ratio_db", "presence_ratio_db", "hf_ratio_db", "effective_bandwidth_hz", "integrated_lufs",
        "true_peak_dbtp"]
SHORT = {"dnsmos_SIG": "SIG", "dnsmos_BAK": "BAK", "dnsmos_OVRL": "OVRL", "dnsmos_P808": "P808",
         "snr_estimate_db": "SNR dB", "pause_rel_speech_db": "pause-speech dB", "low_mid_ratio_db": "low-mid dB",
         "presence_ratio_db": "presence dB", "hf_ratio_db": "HF dB", "effective_bandwidth_hz": "bandwidth Hz",
         "integrated_lufs": "LUFS", "true_peak_dbtp": "TP dBTP"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--prefix", default="eval")
    ap.add_argument("--only", nargs="*", help="subset of variant names")
    a = ap.parse_args()
    cache: dict = {}
    rows, original = [], None
    names = a.only or list(VARIANTS)
    for name in names:
        s = Settings(export_mp3=False, export_video=False, **VARIANTS[name])
        print(f"== {name}", flush=True)
        r = process(a.input, s, job_name=f"{a.prefix}_{name}", cache=cache,
                    log=lambda m: print("   " + m, flush=True))
        table = {row["key"]: row for row in metric_table(r.metrics["original"], r.metrics["enhanced"])}
        if original is None:
            original = {k: table[k]["original"] for k in KEYS if k in table}
        rows.append((name, {k: table[k]["enhanced"] for k in KEYS if k in table},
                     r.timings["processing_s"]))
    head = "| variant | " + " | ".join(SHORT[k] for k in KEYS) + " | time s |"
    lines = [head, "|" + "---|" * (len(KEYS) + 2)]

    def cell(v, k):
        if v is None:
            return "n/a"
        return f"{v:.0f}" if k == "effective_bandwidth_hz" else f"{v:.2f}" if k.startswith("dnsmos") else f"{v:.1f}"

    lines.append("| **original** | " + " | ".join(cell(original.get(k), k) for k in KEYS) + " | |")
    for name, vals, t in rows:
        lines.append(f"| {name} | " + " | ".join(cell(vals.get(k), k) for k in KEYS) + f" | {t:.1f} |")
    md = "\n".join(lines)
    out = OUTPUTS_DIR / f"{a.prefix}_settings_comparison.md"
    out.write_text(md + "\n", encoding="utf-8")
    print("\n" + md + f"\n\nSaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
