"""Render an Anime4K preset or ordered shader chain with FFmpeg and Vulkan."""

from __future__ import annotations

import argparse
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import av

from pipeline.gpu_video import display_dimensions, render_gpu_video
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
_AUTO_DOWNSCALE = ("AutoDownscalePre_x2", "AutoDownscalePre_x4")
_LINE_EFFECTS = {"darken-lines": ("Darken_HQ",), "thin-lines": ("Thin_HQ",)}
STAGES = {
    "clamp-highlights": ("Clamp_Highlights",),
    "auto-downscale": _AUTO_DOWNSCALE,
    "denoise": ("Denoise_Bilateral_Mean",),
    "deblur": ("Deblur_DoG",),
    **_LINE_EFFECTS,
}
for quality in ("M", "UL"):
    STAGES.update({
        f"restore:{quality.lower()}": (f"Restore_CNN_{quality}",),
        f"restore-soft:{quality.lower()}": (f"Restore_CNN_Soft_{quality}",),
        f"upscale:{quality.lower()}": (f"Upscale_CNN_x2_{quality}",),
        f"upscale-denoise:{quality.lower()}": (f"Upscale_Denoise_CNN_x2_{quality}",),
    })


def shader_chain(mode: str, darken_lines: bool, thin_lines: bool, stages: list[str] | None = None) -> list[str]:
    line_passes = []
    if darken_lines:
        line_passes.extend(_LINE_EFFECTS["darken-lines"])
    if thin_lines:
        line_passes.extend(_LINE_EFFECTS["thin-lines"])
    if stages is None:
        passes = ["Clamp_Highlights", *line_passes, *PRESETS[mode], *_AUTO_DOWNSCALE, "Upscale_CNN_x2_S"]
    else:
        passes = [name for stage in stages for name in STAGES[stage]]
        passes.extend(line_passes)
    return [f"Anime4K_{name}.glsl" for name in passes]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    pipeline = parser.add_mutually_exclusive_group()
    pipeline.add_argument("--mode", choices=PRESETS, default="a", help="Use a built-in medium-quality preset")
    pipeline.add_argument("--stage", action="append", choices=STAGES, metavar="STAGE",
                          help="Add a stage in order. Choices: " + ", ".join(STAGES))
    parser.add_argument("--shader-dir", type=Path, default=Path(__file__).resolve().parent / "models" / "anime4k")
    parser.add_argument("--vulkan-device", help="Vulkan device index or name fragment, e.g. NVIDIA")
    parser.add_argument("--target-height", type=int, help="Output height (defaults to the animation profile’s sizing rule)")
    parser.add_argument("--darken-lines", action="store_true", help="Darken lines within a preset or after a custom chain")
    parser.add_argument("--thin-lines", action="store_true", help="Thin lines within a preset or after a custom chain")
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
        passes = shader_chain(args.mode, args.darken_lines, args.thin_lines, args.stage)
        shaders = "\n\n".join((args.shader_dir / name).read_text(encoding="utf-8-sig") for name in passes)
        target = args.target_height if args.target_height is not None else animation_target_height
        dimensions = display_dimensions(source, target)
        description = " -> ".join(args.stage) if args.stage else f"Mode {args.mode.upper()}"
        print(f"Anime4K {description} at {dimensions[0]}x{dimensions[1]}", flush=True)
        render_gpu_video(source, destination, shaders, dimensions, device=args.vulkan_device,
                         start=args.start, duration=args.duration, crf=args.crf, overwrite=args.overwrite)
    except (OSError, ValueError, av.error.FFmpegError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Saved {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
