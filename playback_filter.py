"""Run GPU playback shaders with an optional frame-throughput benchmark."""

from __future__ import annotations

import argparse
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import av

from pipeline.gpu_video import display_dimensions, render_gpu_video
from pipeline.playback_finish import finish_shader


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--shader", type=Path, action="append", default=[], help="Append a libplacebo shader in order")
    parser.add_argument("--target-height", type=int, help="Output height (default: twice the source height)")
    parser.add_argument("--upscaler", choices=("lanczos", "ewa_lanczos", "spline36"), default="lanczos")
    parser.add_argument("--finish", choices=("original", "vivid"), default="original")
    parser.add_argument("--clarity", type=float, default=0, help="Bounded local edge contrast, 0 to 1")
    parser.add_argument("--vulkan-device", help="Vulkan device index or name fragment, e.g. NVIDIA")
    parser.add_argument("--start", type=Fraction, default=Fraction(0))
    parser.add_argument("--duration", type=Fraction)
    parser.add_argument("--crf", type=int, choices=range(52), metavar="0-51", default=15)
    parser.add_argument("--benchmark", action="store_true", help="Measure decoding and shader speed with no output encode")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.benchmark == (args.output is not None):
        parser.error("Select an output video or --benchmark")
    if args.target_height is not None and args.target_height < 2:
        parser.error("--target-height must be at least 2")
    if args.start < 0 or (args.duration is not None and args.duration <= 0):
        parser.error("--start must be nonnegative and --duration must be positive")
    if not 0 <= args.clarity <= 1:
        parser.error("--clarity must be in [0, 1]")

    source = args.input.resolve()
    destination = args.output.resolve() if args.output else None
    try:
        if not source.is_file():
            raise FileNotFoundError(f"Input video not found: {source}")
        if destination is not None:
            if destination.suffix.lower() != ".mp4" or destination == source:
                raise ValueError("Choose a different .mp4 file for the output")
            if destination.exists() and (destination.samefile(source) or not args.overwrite):
                raise FileExistsError(f"Output already exists: {destination}")
        stages = [path.read_text(encoding="utf-8-sig") for path in args.shader]
        stages.append(finish_shader(args.finish == "vivid", args.clarity))
        shaders = "\n\n".join(stage for stage in stages if stage)
        target = args.target_height if args.target_height is not None else lambda height: 2 * height
        dimensions = display_dimensions(source, target)
        print(f"GPU playback at {dimensions[0]}x{dimensions[1]}", flush=True)
        render_gpu_video(source, destination, shaders, dimensions, device=args.vulkan_device,
                         start=args.start, duration=args.duration, crf=args.crf, overwrite=args.overwrite,
                         upscaler=args.upscaler)
    except (OSError, ValueError, av.error.FFmpegError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if destination:
        print(f"Saved {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
