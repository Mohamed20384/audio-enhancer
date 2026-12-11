"""End-to-end enhancement pipeline.

    decode -> channel analysis -> resample once to 48 kHz -> Reduce Noise (AI)
    -> Enhance Voice (AI restoration + adaptive EQ + de-esser + compressor)
    -> loudness normalisation + true-peak limiting -> export -> analysis/report

Rules the pipeline follows:
* the input file is only read; all outputs go to a new job folder,
* exactly one resampling step (to the 48 kHz the models need),
* every stage is time-aligned (no latency), so output length == input length,
* dual-mono stereo (identical L/R, typical for voice-overs) is processed once as
  mono and written back as stereo; real stereo is processed per channel,
* 0 % / disabled stages are exact bypasses.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import soxr

from . import dsp
from .audio_analyzer import compare, noise_psd_min_stats
from .audio_loader import MediaInfo, encode_mp3, load_audio, probe, write_wav
from .config import OUTPUTS_DIR, PROCESSING_SR, setup_environment
from .loudness_normalizer import integrated_loudness, normalize_loudness, safety_limit
from .model_store import device_summary
from .noise_reduction import reduce_noise
from .video_processor import mux_enhanced_audio, output_container, verify_remux
from .voice_enhancement import enhance_voice


@dataclass
class Settings:
    normalize: bool = True
    target_lufs: float = -23.0
    true_peak_dbtp: float = -1.0
    reduce_noise: bool = True
    noise_strength: float = 70.0
    noise_model: str = "deepfilternet3"
    enhance_voice: bool = True
    enhance_intensity: float = 50.0
    ai_restoration: bool = True
    channel_mode: str = "auto"          # auto | mono | stereo
    export_mp3: bool = True
    mp3_bitrate_kbps: int = 320
    export_video: bool = True
    save_stages: bool = False
    make_previews: bool = False
    analyze_dnsmos: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Result:
    job_dir: Path
    input_path: Path
    info: MediaInfo
    settings: Settings
    original: np.ndarray
    original_sr: int
    enhanced: np.ndarray
    enhanced_sr: int
    channel_mode: str
    files: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    stages: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    device: str = ""


class _Progress:
    """Maps per-stage progress onto one 0..1 bar with stage weights."""

    def __init__(self, cb: Optional[Callable[[float, str], None]], weights: dict):
        self.cb = cb
        self.weights = weights
        self.total = sum(weights.values())
        self.done = 0.0

    def stage(self, name: str, message: str):
        self.name = name
        self.message = message
        self._emit(0.0)
        return lambda p: self._emit(p)

    def _emit(self, p: float):
        if self.cb:
            frac = (self.done + self.weights.get(self.name, 0) * float(np.clip(p, 0, 1))) / self.total
            self.cb(min(frac, 1.0), self.message)

    def finish(self):
        self.done += self.weights.get(self.name, 0)
        self._emit(0.0) if self.cb else None


def _safe_stem(path: Path) -> str:
    stem = re.sub(r"[^\w\-]+", "_", path.stem).strip("_")
    return stem[:60] or "audio"


def _channel_mode(audio: np.ndarray, requested: str) -> str:
    c = audio.shape[1]
    if c == 1:
        return "mono"
    if requested in ("mono", "stereo"):
        return "dual_mono" if requested == "mono" else "stereo"
    corr = float(np.corrcoef(audio[:, 0], audio[:, 1])[0, 1]) if np.std(audio) > 0 else 1.0
    diff = abs(dsp.rms_db(audio[:, 0]) - dsp.rms_db(audio[:, 1]))
    return "dual_mono" if corr > 0.999 and diff < 0.5 else "stereo"


def process(input_path: str | Path, settings: Settings | None = None, out_root: Path = OUTPUTS_DIR,
            job_name: str | None = None, log: Optional[Callable[[str], None]] = None,
            progress: Optional[Callable[[float, str], None]] = None,
            cache: Optional[dict] = None) -> Result:
    """Run the pipeline. ``cache`` (a dict kept by the caller, e.g. the UI session)
    stores the noise-reduction output and the AI-restoration waveform, so changing
    only the intensity / loudness settings re-runs in seconds."""
    setup_environment()
    settings = settings or Settings()
    input_path = Path(input_path)
    t_start = time.perf_counter()
    timings: dict = {}
    notes: list = []
    say = log or (lambda m: None)

    nr_on = settings.reduce_noise and settings.noise_strength > 0
    ev_on = settings.enhance_voice and settings.enhance_intensity > 0
    weights = {"load": 2, "noise": (12 if settings.noise_model == "mossformer2_se_48k" else 3) if nr_on else 0,
               "voice": (40 if settings.ai_restoration else 3) if ev_on else 0,
               "loudness": 2, "export": 3, "analysis": 4}
    prog = _Progress(progress, weights)

    # ------------------------------------------------------------------ load
    p = prog.stage("load", "Decoding input")
    t = time.perf_counter()
    info = probe(input_path)
    original, sr0, info = load_audio(input_path, info)
    stem = _safe_stem(input_path)
    job_dir = Path(out_root) / (job_name or f"{stem}_{datetime.now():%Y%m%d_%H%M%S}")
    job_dir.mkdir(parents=True, exist_ok=True)
    files = {"original_audio_wav": write_wav(job_dir / f"{stem}_original_audio.wav", original, sr0, "FLOAT")}
    mode = _channel_mode(original, settings.channel_mode)
    out_channels = original.shape[1]
    work = original.mean(axis=1, keepdims=True) if mode == "dual_mono" else original
    if mode == "dual_mono":
        notes.append("Left and right channels are identical (dual mono); processed once as mono and "
                     "written back as stereo.")
    if sr0 != PROCESSING_SR:
        work = soxr.resample(work, sr0, PROCESSING_SR, quality="VHQ").astype(np.float32)
        notes.append(f"Resampled once from {sr0} Hz to {PROCESSING_SR} Hz (soxr VHQ) for the AI models.")
    work = np.ascontiguousarray(work, dtype=np.float32)
    stage_files = {}
    if settings.save_stages:
        stage_files["1_input_48k"] = work.copy()
    timings["load_s"] = time.perf_counter() - t
    p(1.0)
    prog.finish()

    stages: dict = {}
    st_ = input_path.stat()
    stage_key: tuple = (str(input_path.resolve()), st_.st_mtime_ns, st_.st_size, mode)
    # ------------------------------------------------------------------ noise
    if nr_on:
        p = prog.stage("noise", f"Reducing noise ({settings.noise_model})")
        t = time.perf_counter()
        stage_key = stage_key + ("nr", settings.noise_model, float(settings.noise_strength))
        if cache is not None and stage_key in cache:
            say("Reusing cached noise reduction (settings unchanged)")
            work = cache[stage_key].copy()
        else:
            say(f"Reduce Noise: {settings.noise_model}, strength {settings.noise_strength:.0f}%")
            work = reduce_noise(work, settings.noise_strength, settings.noise_model, say, p)
            if cache is not None:
                cache[stage_key] = work.copy()
        timings["noise_reduction_s"] = time.perf_counter() - t
        stages["noise_reduction"] = {"model": settings.noise_model, "strength": settings.noise_strength}
        if settings.save_stages:
            stage_files["2_after_noise_reduction"] = work.copy()
        prog.finish()
    else:
        stages["noise_reduction"] = {"active": False}

    # ------------------------------------------------------------------ voice
    if ev_on:
        p = prog.stage("voice", "Enhancing voice" + (" (AI restoration)" if settings.ai_restoration else ""))
        t = time.perf_counter()
        say(f"Enhance Voice: intensity {settings.enhance_intensity:.0f}%, AI restoration "
            f"{'on' if settings.ai_restoration else 'off'}")
        noise_psd = noise_psd_min_stats(dsp.to_mono(work), PROCESSING_SR)
        work, stages["voice_enhancement"] = enhance_voice(
            work, settings.enhance_intensity, settings.ai_restoration, noise_psd, say, p,
            cache=cache, cache_key=stage_key)
        timings["voice_enhancement_s"] = time.perf_counter() - t
        if settings.save_stages:
            stage_files["3_after_voice_enhancement"] = work.copy()
        prog.finish()
    else:
        stages["voice_enhancement"] = {"active": False}

    if mode == "dual_mono" and out_channels == 2:
        work = np.repeat(work, 2, axis=1)

    # ------------------------------------------------------------------ loudness
    p = prog.stage("loudness", "Loudness normalisation")
    t = time.perf_counter()
    if settings.normalize:
        work, stages["loudness"] = normalize_loudness(work, PROCESSING_SR, settings.target_lufs,
                                                      settings.true_peak_dbtp)
    else:
        work, lim = safety_limit(work, PROCESSING_SR, settings.true_peak_dbtp)
        stages["loudness"] = {"active": False, "safety_limiter": lim,
                              "output_lufs": round(integrated_loudness(work, PROCESSING_SR), 2)}
    timings["loudness_s"] = time.perf_counter() - t
    prog.finish()
    enhanced = np.ascontiguousarray(work, dtype=np.float32)

    # ------------------------------------------------------------------ export
    p = prog.stage("export", "Exporting")
    t = time.perf_counter()
    files["enhanced_wav"] = write_wav(job_dir / f"{stem}_enhanced.wav", enhanced, PROCESSING_SR, "PCM_24")
    if settings.export_mp3:
        files["enhanced_mp3"] = encode_mp3(files["enhanced_wav"], job_dir / f"{stem}_enhanced.mp3",
                                           settings.mp3_bitrate_kbps)
    if settings.export_video and info.has_video:
        say("Muxing enhanced audio into a copy of the video (video stream copied)")
        out_video = job_dir / f"{stem}_enhanced{output_container(input_path)}"
        files["enhanced_video"] = mux_enhanced_audio(input_path, files["enhanced_wav"], out_video, info)
        stages["video"] = verify_remux(input_path, out_video)
    if settings.save_stages:
        sd = job_dir / "stages"
        for name, arr in stage_files.items():
            files[f"stage_{name}"] = write_wav(sd / f"{name}.wav", arr, PROCESSING_SR, "FLOAT")
        files["stage_4_final"] = files["enhanced_wav"]
    timings["export_s"] = time.perf_counter() - t
    prog.finish()

    # ------------------------------------------------------------------ analysis
    p = prog.stage("analysis", "Measuring before / after")
    t = time.perf_counter()
    metrics = compare(original, sr0, enhanced, PROCESSING_SR, with_dnsmos=settings.analyze_dnsmos)
    timings["analysis_s"] = time.perf_counter() - t
    timings["processing_s"] = sum(v for k, v in timings.items() if k not in ("analysis_s",))
    timings["total_s"] = time.perf_counter() - t_start
    dur = len(original) / sr0
    timings["real_time_factor"] = timings["processing_s"] / dur if dur else None
    timings = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in timings.items()}

    result = Result(job_dir=job_dir, input_path=input_path, info=info, settings=settings,
                    original=original, original_sr=sr0, enhanced=enhanced, enhanced_sr=PROCESSING_SR,
                    channel_mode=mode, files=files, timings=timings, stages=stages, metrics=metrics,
                    notes=notes, device=device_summary())
    if settings.make_previews:
        files.update(make_previews(result))
    from .report import write_report

    files.update(write_report(result))
    p(1.0)
    prog.finish()
    return result


def preview_mp3(audio: np.ndarray, sr: int, mp3_path: Path) -> Path:
    """Browser preview: always 48 kHz so original and enhanced previews carry the
    same MP3 encoder delay and stay sample-aligned for A/B switching."""
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    if sr != PROCESSING_SR:
        audio = soxr.resample(audio, sr, PROCESSING_SR, quality="HQ")
    wav = mp3_path.with_suffix(".tmp.wav")
    write_wav(wav, audio, PROCESSING_SR, "PCM_16")
    encode_mp3(wav, mp3_path, 160)
    wav.unlink(missing_ok=True)
    return mp3_path


def make_previews(result: Result) -> dict:
    d = result.job_dir / "preview"
    return {
        "preview_original": preview_mp3(result.original, result.original_sr, d / "original.mp3"),
        "preview_enhanced": preview_mp3(result.enhanced, result.enhanced_sr, d / "enhanced.mp3"),
    }


def save_settings(path: Path, settings: Settings) -> None:
    path.write_text(json.dumps(settings.to_dict(), indent=2))
