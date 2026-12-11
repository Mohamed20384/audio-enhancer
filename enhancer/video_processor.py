"""Create a copy of a video with the enhanced audio track.

The video stream (and subtitles/chapters/metadata) is stream-copied, so the
picture is bit-identical to the source; only the audio is re-encoded. The
original audio stream's start offset is preserved, so A/V sync is unchanged.
The source file is never modified.
"""
from __future__ import annotations

from pathlib import Path

from .audio_loader import MediaInfo, ffmpeg_bin, probe, run

_AUDIO_CODEC = {
    ".webm": ["-c:a", "libopus", "-b:a", "192k"],
    ".mkv": ["-c:a", "aac", "-b:a", "256k"],
    ".mov": ["-c:a", "aac", "-b:a", "256k"],
    ".mp4": ["-c:a", "aac", "-b:a", "256k"],
    ".m4v": ["-c:a", "aac", "-b:a", "256k"],
}


def output_container(src: Path) -> str:
    ext = src.suffix.lower()
    return ext if ext in _AUDIO_CODEC else ".mp4"


def mux_enhanced_audio(video_path: str | Path, audio_wav: str | Path, out_path: str | Path,
                       info: MediaInfo | None = None) -> Path:
    video_path, out_path = Path(video_path), Path(out_path)
    if out_path.resolve() == video_path.resolve():
        raise ValueError("Refusing to overwrite the original video.")
    info = info or probe(video_path)
    if not info.has_video:
        raise ValueError("Input has no video stream.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    codec = _AUDIO_CODEC.get(out_path.suffix.lower(), _AUDIO_CODEC[".mp4"])
    offset = info.audio_start_s - info.video_start_s
    cmd = [ffmpeg_bin(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
           "-i", str(video_path)]
    if abs(offset) > 1e-4:
        cmd += ["-itsoffset", f"{offset:.6f}"]
    cmd += ["-i", str(audio_wav),
            "-map", "0", "-map", "-0:a", "-map", "1:a:0",
            "-c", "copy", *codec, "-ar", "48000",
            "-map_metadata", "0", "-map_chapters", "0",
            "-metadata:s:a:0", "title=Enhanced audio", "-disposition:a:0", "default"]
    if out_path.suffix.lower() in (".mp4", ".m4v", ".mov"):
        cmd += ["-movflags", "+faststart"]
    cmd.append(str(out_path))
    run(cmd)
    return out_path


def video_stream_md5(path: str | Path) -> str:
    """MD5 of the first video stream's packets (identical => picture not re-encoded)."""
    proc = run([ffmpeg_bin(), "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path),
                "-map", "0:v:0", "-c", "copy", "-f", "streamhash", "-hash", "md5", "-"])
    return proc.stdout.decode().strip().split("=")[-1]


def verify_remux(original: str | Path, remuxed: str | Path) -> dict:
    """Compare stream properties of source and output (video must be untouched)."""
    a, b = probe(original), probe(remuxed)
    return {
        "video_packets_identical": video_stream_md5(original) == video_stream_md5(remuxed),
        "video_codec_same": a.video_codec == b.video_codec,
        "resolution_same": (a.width, a.height) == (b.width, b.height),
        "fps_same": a.fps is not None and b.fps is not None and abs(a.fps - b.fps) < 1e-3,
        "duration_original_s": round(a.duration_s, 3),
        "duration_output_s": round(b.duration_s, 3),
        "audio_codec_output": b.audio_codec,
        "audio_sample_rate_output": b.sample_rate,
    }
