"""Render an Anime4K shader preset with FFmpeg and Vulkan."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import av

from pipeline.postprocess import compute_target_dimensions
from upscale_clip import animation_target_height


_RESTORE = "Restore_CNN_M"
_SOFT = "Restore_CNN_Soft_M"
_UPSCALE = "Upscale_CNN_x2_M"
_DENOISE = "Upscale_Denoise_CNN_x2_M"
PRESETS = {
    "a": (_RESTORE, _UPSCALE),
    "b": (_SOFT, _UPSCALE),
    "c": (_DENOISE,),
    "a+a": (_RESTORE, _UPSCALE, _RESTORE),
    "b+b": (_SOFT, _UPSCALE, _SOFT),
    "c+a": (_DENOISE, _RESTORE),
}


def shader_chain(mode: str, darken_lines: bool, thin_lines: bool) -> list[str]:
    passes = ["Clamp_Highlights"]
    if darken_lines:
        passes.append("Darken_HQ")
    if thin_lines:
        passes.append("Thin_HQ")
    passes.extend(PRESETS[mode])
    passes.extend(("AutoDownscalePre_x2", "AutoDownscalePre_x4", "Upscale_CNN_x2_S"))
    return [f"Anime4K_{name}.glsl" for name in passes]


def output_dimensions(source: Path, target_height: int | None) -> tuple[int, int, int]:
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
        target = target_height if target_height is not None else animation_target_height(height)
        width, height = compute_target_dimensions(width, height, 1, target, sar)
        return width, height, video.index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=PRESETS, default="a")
    parser.add_argument("--shader-dir", type=Path, default=Path(__file__).resolve().parent / "models" / "anime4k")
    parser.add_argument("--vulkan-device", help="Vulkan device index or name fragment, e.g. NVIDIA")
    parser.add_argument("--target-height", type=int, help="Output height (defaults to the animation profile’s sizing rule)")
    parser.add_argument("--darken-lines", action="store_true")
    parser.add_argument("--thin-lines", action="store_true")
    parser.add_argument("--start", type=Fraction, default=Fraction(0))
    parser.add_argument("--duration", type=Fraction)
    parser.add_argument("--crf", type=int, choices=range(52), metavar="0-51", default=15)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.target_height is not None and args.target_height < 2:
        parser.error("--target-height must be at least 2")
    if args.start < 0 or (args.duration is not None and args.duration <= 0):
        parser.error("--start must be nonnegative and --duration must be positive")
    source, destination = args.input.resolve(), args.output.resolve()

    try:
        if not source.is_file():
            raise FileNotFoundError(f"Input video not found: {source}")
        if destination.suffix.lower() != ".mp4" or destination == source:
            raise ValueError("Choose a different .mp4 file for the output")
        if destination.exists() and (destination.samefile(source) or not args.overwrite):
            raise FileExistsError(f"Output already exists: {destination}")
        passes = shader_chain(args.mode, args.darken_lines, args.thin_lines)
        shaders = "\n\n".join((args.shader_dir / name).read_text(encoding="utf-8-sig") for name in passes)
        width, height, index = output_dimensions(source, args.target_height)
        print(f"Anime4K Mode {args.mode.upper()} at {width}x{height}", flush=True)
        device = "vulkan=anime"
        if args.vulkan_device:
            device += f":{args.vulkan_device}"

        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".anime4k-", dir=destination.parent) as temporary:
            work = Path(temporary)
            (work / "anime.hook").write_text(shaders, encoding="utf-8")
            command = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-xerror",
                       "-init_hw_device", device, "-filter_hw_device", "anime"]
            if args.start:
                command.extend(["-ss", f"{float(args.start):.9f}"])
            command.extend(["-i", str(source)])
            if args.start:
                command.extend(["-ss", "0"])
            if args.duration is not None:
                command.extend(["-t", f"{float(args.duration):.9f}"])
            output = work / "render.mp4"
            command.extend([
                "-map", f"0:{index}", "-map", "0:a?",
                "-vf", (f"hwupload,libplacebo=w={width}:h={height}:format=yuv420p:custom_shader_path=anime.hook,"
                        "hwdownload,format=yuv420p,setsar=1"),
                "-c:v", "libx264", "-preset", "fast", "-crf", str(args.crf), "-c:a", "copy",
                "-fps_mode", "passthrough", "-movflags", "+faststart", str(output),
            ])
            subprocess.run(command, cwd=work, check=True)
            if args.overwrite:
                output.replace(destination)
            else:
                os.link(output, destination)
    except (OSError, ValueError, av.error.FFmpegError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Saved {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
