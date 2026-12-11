"""Command-line front end for the enhancement pipeline.

Example (PowerShell):
    .\\.venv\\Scripts\\python.exe enhance_cli.py "C:\\path\\to\\video.mp4" --intensity 50 --noise-strength 70
"""
from __future__ import annotations

import argparse
import sys
import time

from enhancer.pipeline import Settings, process


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Local AI audio enhancer (Normalize / Enhance Voice / Reduce Noise)")
    ap.add_argument("input", help="audio or video file (never modified)")
    ap.add_argument("--out-dir", default=None, help="output root folder (default: ./outputs)")
    ap.add_argument("--job-name", default=None, help="name of the job sub-folder")
    ap.add_argument("--no-normalize", action="store_true")
    ap.add_argument("--target-lufs", type=float, default=-23.0)
    ap.add_argument("--true-peak", type=float, default=-1.0, help="true-peak ceiling in dBTP")
    ap.add_argument("--no-denoise", action="store_true")
    ap.add_argument("--noise-strength", type=float, default=70.0, help="0-100 %%")
    ap.add_argument("--noise-model", choices=["deepfilternet3", "mossformer2_se_48k"], default="deepfilternet3")
    ap.add_argument("--no-enhance", action="store_true")
    ap.add_argument("--intensity", type=float, default=50.0, help="Enhance Voice intensity 0-100 %%")
    ap.add_argument("--no-ai-restoration", action="store_true", help="skip the MossFormer2_SR_48K stage")
    ap.add_argument("--channel-mode", choices=["auto", "mono", "stereo"], default="auto")
    ap.add_argument("--no-mp3", action="store_true")
    ap.add_argument("--no-video", action="store_true", help="do not create the enhanced video copy")
    ap.add_argument("--save-stages", action="store_true", help="write WAVs after each stage")
    ap.add_argument("--no-dnsmos", action="store_true")
    a = ap.parse_args(argv)

    s = Settings(
        normalize=not a.no_normalize, target_lufs=a.target_lufs, true_peak_dbtp=a.true_peak,
        reduce_noise=not a.no_denoise, noise_strength=a.noise_strength, noise_model=a.noise_model,
        enhance_voice=not a.no_enhance, enhance_intensity=a.intensity, ai_restoration=not a.no_ai_restoration,
        channel_mode=a.channel_mode, export_mp3=not a.no_mp3, export_video=not a.no_video,
        save_stages=a.save_stages, analyze_dnsmos=not a.no_dnsmos,
    )
    last = [0.0]

    def progress(frac, msg):
        now = time.time()
        if now - last[0] > 2 or frac >= 1:
            print(f"  [{frac * 100:5.1f}%] {msg}", flush=True)
            last[0] = now

    kwargs = {"settings": s, "job_name": a.job_name, "log": lambda m: print("  " + m, flush=True),
              "progress": progress}
    if a.out_dir:
        from pathlib import Path

        kwargs["out_root"] = Path(a.out_dir)
    r = process(a.input, **kwargs)
    print("\nDone.")
    print(f"  job folder : {r.job_dir}")
    for k, v in r.files.items():
        print(f"  {k:28s} {v}")
    print(f"  processing : {r.timings['processing_s']:.1f} s (RTF {r.timings['real_time_factor']:.2f}x) on {r.device}")
    print("\nFindings:")
    import json

    rep = json.loads(r.files["report_json"].read_text(encoding="utf-8"))
    for f in rep["findings"]:
        print("  - " + f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
