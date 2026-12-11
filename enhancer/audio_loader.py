"""Decode any audio or video file into a float32 array using FFmpeg.

FFmpeg handles every container/codec (MP4, MOV, MKV, M4A, MP3, FLAC, ...), so the
rest of the pipeline only ever sees ``np.ndarray`` of shape ``[samples, channels]``.
The source file is only ever read, never written.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf


class FFmpegNotFound(RuntimeError):
    pass


def _tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise FFmpegNotFound(
            f"'{name}' was not found on PATH. Install FFmpeg (e.g. `winget install Gyan.FFmpeg`) "
            "and restart the terminal."
        )
    return path


def ffmpeg_bin() -> str:
    return _tool("ffmpeg")


def ffprobe_bin() -> str:
    return _tool("ffprobe")


def run(cmd: list[str], input_bytes: Optional[bytes] = None) -> subprocess.CompletedProcess:
    """Run a command, raising a readable error that includes FFmpeg's stderr."""
    proc = subprocess.run(cmd, input=input_bytes, capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        tail = "\n".join(err[-12:])
        raise RuntimeError(f"Command failed ({Path(cmd[0]).name}, exit {proc.returncode}):\n{tail}")
    return proc


@dataclass
class MediaInfo:
    path: str
    container: str
    duration_s: float
    has_video: bool
    has_audio: bool
    audio_codec: Optional[str] = None
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    channel_layout: Optional[str] = None
    audio_bitrate_kbps: Optional[float] = None
    audio_start_s: float = 0.0
    video_codec: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    video_start_s: float = 0.0
    audio_stream_count: int = 0
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _fps(rate: Optional[str]) -> Optional[float]:
    if not rate or rate in ("0/0", "0"):
        return None
    try:
        num, den = rate.split("/")
        return float(num) / float(den) if float(den) else None
    except ValueError:
        return None


def probe(path: str | Path) -> MediaInfo:
    path = str(path)
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    proc = run([
        ffprobe_bin(), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", path,
    ])
    meta = json.loads(proc.stdout.decode("utf-8", "replace"))
    streams = meta.get("streams", [])
    fmt = meta.get("format", {})
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    # Cover art in MP3/M4A shows up as a video stream with attached_pic; ignore it.
    video = [
        s for s in streams
        if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
    ]
    info = MediaInfo(
        path=path,
        container=fmt.get("format_name", ""),
        duration_s=float(fmt.get("duration") or 0.0),
        has_video=bool(video),
        has_audio=bool(audio),
        audio_stream_count=len(audio),
    )
    if audio:
        a = audio[0]
        info.audio_codec = a.get("codec_name")
        info.sample_rate = int(a["sample_rate"]) if a.get("sample_rate") else None
        info.channels = int(a.get("channels") or 0) or None
        info.channel_layout = a.get("channel_layout")
        br = a.get("bit_rate") or (fmt.get("bit_rate") if not video else None)
        info.audio_bitrate_kbps = round(float(br) / 1000, 1) if br else None
        info.audio_start_s = float(a.get("start_time") or 0.0)
        if not info.duration_s and a.get("duration"):
            info.duration_s = float(a["duration"])
    if video:
        v = video[0]
        info.video_codec = v.get("codec_name")
        info.width = v.get("width")
        info.height = v.get("height")
        info.fps = _fps(v.get("avg_frame_rate")) or _fps(v.get("r_frame_rate"))
        info.video_start_s = float(v.get("start_time") or 0.0)
    return info


def load_audio(path: str | Path, info: Optional[MediaInfo] = None, max_channels: int = 2,
               target_sr: Optional[int] = None) -> tuple[np.ndarray, int, MediaInfo]:
    """Decode the first audio stream to float32 ``[samples, channels]``.

    The native sample rate is kept unless ``target_sr`` is given (the pipeline
    does its own high-quality resampling with soxr). Inputs with more than
    ``max_channels`` channels are downmixed by FFmpeg.
    """
    info = info or probe(path)
    if not info.has_audio:
        raise ValueError("This file has no audio stream.")
    channels = min(info.channels or 2, max_channels)
    sr = target_sr or info.sample_rate or 48000
    cmd = [
        ffmpeg_bin(), "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(path), "-map", "0:a:0", "-vn", "-sn", "-dn",
        "-ac", str(channels), "-ar", str(sr), "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    proc = run(cmd)
    audio = np.frombuffer(proc.stdout, dtype="<f4")
    if audio.size == 0:
        raise ValueError("Decoded audio is empty.")
    audio = audio[: (audio.size // channels) * channels].reshape(-1, channels).copy()
    return audio, sr, info


def write_wav(path: str | Path, audio: np.ndarray, sr: int, subtype: str = "PCM_24") -> Path:
    """Write ``[samples, channels]`` (or 1-D) audio. 24-bit PCM by default."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.clip(audio, -1.0, 1.0) if subtype.startswith("PCM") else audio
    sf.write(str(path), data, sr, subtype=subtype)
    return path


def encode_mp3(wav_path: str | Path, mp3_path: str | Path, bitrate_kbps: int = 320) -> Path:
    mp3_path = Path(mp3_path)
    run([
        ffmpeg_bin(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", f"{bitrate_kbps}k", str(mp3_path),
    ])
    return mp3_path


def extract_original_audio(video_path: str | Path, out_wav: str | Path) -> Path:
    """Lossless decode of a video's first audio track to a float WAV (video untouched)."""
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    run([
        ffmpeg_bin(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video_path), "-map", "0:a:0", "-vn", "-c:a", "pcm_f32le", str(out_wav),
    ])
    return out_wav
