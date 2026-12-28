"""Shared Vulkan shader host for video filters, exports, and throughput checks."""

from __future__ import annotations

import os
import subprocess
import time
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

import av

from pipeline.postprocess import compute_target_dimensions
from pipeline.resources import has_nvenc


def display_dimensions(source: Path, target_height: int | Callable[[int], int]) -> tuple[int, int, int]:
    with av.open(str(source)) as clip:
        video = next((stream for stream in clip.streams.video
                      if not stream.disposition & stream.disposition.attached_pic), None)
        if video is None:
            raise ValueError("The input has no video stream")
        if video.codec_context.color_trc in (16, 18):
            raise ValueError("This shader pipeline requires SDR footage")
        frame = next(clip.decode(video), None)
        if frame is None:
            raise ValueError("The input contains no decoded video frames")
        if frame.rotation % 90:
            raise ValueError("Only right-angle display rotation is supported")
        width, height = frame.width, frame.height
        sar = video.sample_aspect_ratio or Fraction(1)
        if frame.rotation % 180:
            width, height, sar = height, width, 1 / sar
        target = target_height(height) if callable(target_height) else target_height
        width, height = compute_target_dimensions(width, height, 1, target, sar)
        return width, height, video.index


def render_gpu_video(
    source: Path, destination: Path | None, shaders: str, dimensions: tuple[int, int, int], *,
    device: str | None, start: Fraction, duration: Fraction | None, crf: int,
    overwrite: bool, upscaler: str = "spline36",
) -> None:
    """Export a shader stack or measure decoding and GPU rendering without encoding."""
    width, height, stream = dimensions
    vulkan_device = f"vulkan=playback:{device}" if device else "vulkan=playback"
    folder = destination.parent if destination else None
    if destination is not None:
        folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gpu-video-", dir=folder) as temporary:
        work = Path(temporary)
        filters = f"hwupload,libplacebo=w={width}:h={height}:format=yuv420p:upscaler={upscaler}"
        if shaders:
            (work / "playback.hook").write_text(shaders, encoding="utf-8")
            filters += ":custom_shader_path=playback.hook"
        command = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-xerror",
                   "-init_hw_device", vulkan_device, "-filter_hw_device", "playback"]
        if start:
            command.extend(["-ss", f"{float(start):.9f}"])
        command.extend(["-i", str(source)])
        if start:
            command.extend(["-ss", "0"])
        if duration is not None:
            command.extend(["-t", f"{float(duration):.9f}"])
        command.extend(["-map", f"0:{stream}"])
        if destination is None:
            command.extend(["-vf", filters, "-an", "-fps_mode", "passthrough", "-progress", "pipe:1",
                            "-f", "null", "-"])
            before = time.perf_counter()
            result = subprocess.run(command, cwd=work, stdout=subprocess.PIPE, text=True, check=True)
            elapsed = time.perf_counter() - before
            frames = [int(line.partition("=")[2]) for line in result.stdout.splitlines() if line.startswith("frame=")]
            if not frames or not frames[-1]:
                raise ValueError("No frames reached the GPU filter")
            print(f"{frames[-1]} frames in {elapsed:.2f}s ({frames[-1] / elapsed:.1f} fps, decoding + GPU filters)")
            return

        output = work / "render.mp4"
        encode_args = (
            ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(crf)]
            if has_nvenc()
            else ["-c:v", "libx264", "-preset", "fast", "-crf", str(crf)]
        )
        command.extend([
            "-map", "0:a?", "-vf", filters + ",hwdownload,format=yuv420p,setsar=1",
            *encode_args, "-c:a", "copy",
            "-fps_mode", "passthrough", "-movflags", "+faststart", str(output),
        ])
        subprocess.run(command, cwd=work, check=True)
        with av.open(str(output)) as rendered:
            if not rendered.streams.video or next(rendered.decode(video=0), None) is None:
                raise ValueError("No frames were rendered for the requested time range")
        if overwrite:
            output.replace(destination)
        else:
            os.link(output, destination)
