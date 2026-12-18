"""Video stream inspection via ffprobe."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VideoMetadata:
    """Metadata extracted from a source video container."""

    width: int
    height: int
    r_frame_rate: str
    has_audio: bool
    nb_frames: int | None
    duration: float | None
    pix_fmt: str | None
    color_space: str | None
    color_transfer: str | None
    color_primaries: str | None


def _parse_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        parsed = int(str(value))
        return parsed if parsed > 0 else None
    except (ValueError, TypeError):
        return None


def _parse_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(str(value))
        return parsed if parsed > 0 else None
    except (ValueError, TypeError):
        return None


def probe_video(input_path: str | Path, ffprobe_bin: str = "ffprobe") -> VideoMetadata:
    """Extract primary video stream dimensions, exact rational FPS, and audio presence."""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input video not found: {path}")

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    streams = payload.get("streams", [])
    fmt = payload.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise ValueError(f"No video stream found in: {path}")

    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    width = int(video_stream["width"])
    height = int(video_stream["height"])
    r_frame_rate = str(video_stream.get("r_frame_rate") or "").strip()
    if not r_frame_rate or r_frame_rate == "0/0":
        r_frame_rate = str(video_stream.get("avg_frame_rate") or "").strip()
    if not r_frame_rate or r_frame_rate == "0/0":
        raise ValueError(f"Could not determine rational frame rate for: {path}")

    nb_frames = _parse_int(video_stream.get("nb_frames"))
    duration = _parse_float(video_stream.get("duration")) or _parse_float(fmt.get("duration"))
    if nb_frames is None and duration is not None and "/" in r_frame_rate:
        num_s, den_s = r_frame_rate.split("/", 1)
        num, den = int(num_s), int(den_s)
        if den > 0:
            nb_frames = max(1, round(duration * num / den))

    return VideoMetadata(
        width=width,
        height=height,
        r_frame_rate=r_frame_rate,
        has_audio=has_audio,
        nb_frames=nb_frames,
        duration=duration,
        pix_fmt=video_stream.get("pix_fmt"),
        color_space=video_stream.get("color_space"),
        color_transfer=video_stream.get("color_transfer"),
        color_primaries=video_stream.get("color_primaries"),
    )
