"""Double the frame rate of a finished SDR clip with RIFE and copy its audio."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np
from av.video.reformatter import VideoReformatter

from pipeline.adaptive import is_cut
from pipeline.postprocess import vivid_rgb24
from pipeline.timed_video import source_rgb


def extract_frames(source: Path, folder: Path, vivid: bool) -> tuple[int, Fraction, Fraction, set[int]]:
    converter = VideoReformatter()
    holds = set()
    previous = None
    count = 0
    with av.open(str(source)) as clip:
        video = next((stream for stream in clip.streams.video
                      if not stream.disposition & stream.disposition.attached_pic), None)
        if video is None or video.average_rate is None:
            raise ValueError("A video stream with a known frame rate is required")
        if video.codec_context.color_trc in (16, 18):
            raise ValueError("This interpolation pipeline requires SDR footage")
        if clip.start_time not in (None, 0):
            raise ValueError("Use a finished clip with a zero-based timeline")
        rate = video.average_rate
        sar = video.sample_aspect_ratio or Fraction(1)
        video.thread_type = "AUTO"
        for frame in clip.decode(video):
            if frame.pts is None or abs(frame.pts * frame.time_base - count / rate) > frame.time_base:
                raise ValueError("The frame timestamps must follow the declared constant frame rate from time zero")
            if frame.rotation or frame.width % 2 or frame.height % 2 or frame.interlaced_frame:
                raise ValueError("Use progressive footage with even dimensions and display rotation already applied")

            rgb = source_rgb(frame, converter)
            thumbnail = cv2.resize(rgb, (80, 42), interpolation=cv2.INTER_AREA)
            if previous is not None and (is_cut(previous, thumbnail) or cv2.absdiff(previous, thumbnail).mean() <= 0.2):
                holds.add(count - 1)
            previous = thumbnail
            if vivid:
                rgb = vivid_rgb24(rgb)
            path = folder / f"{count + 1:08d}.png"
            if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Could not write frame {count + 1}")
            count += 1
            if count % 120 == 0:
                print(f"Decoded {count} frames", flush=True)
    if count < 2:
        raise ValueError("Interpolation requires at least two video frames")
    holds.add(count - 1)
    return count, rate, sar, holds


def restore_original_frames(original: Path, doubled: Path, count: int, holds: set[int]) -> None:
    """Keep source frames at their exact positions and hold across cuts."""
    for index in range(count):
        source = original / f"{index + 1:08d}.png"
        original_slot = doubled / f"{2 * index + 1:08d}.png"
        midpoint = doubled / f"{2 * index + 2:08d}.png"
        if not midpoint.is_file() or midpoint.stat().st_size == 0:
            raise RuntimeError(f"RIFE did not produce frame {2 * index + 2}")
        slots = (original_slot, midpoint) if index in holds else (original_slot,)
        for slot in slots:
            slot.unlink(missing_ok=True)
            os.link(source, slot)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Finished progressive SDR video at constant frame rate")
    parser.add_argument("output", type=Path, help="Destination MP4 at double the input frame rate")
    parser.add_argument("--rife-dir", type=Path, default=Path(__file__).resolve().parent / "models" / "rife-runtime",
                        help="Folder containing the rife-ncnn-vulkan executable and rife-v4.6 model folder")
    parser.add_argument("--gpu", type=int, help="Vulkan device index (automatic when omitted)")
    parser.add_argument("--uhd", action="store_true", help="Use RIFE's UHD mode for large frames")
    parser.add_argument("--finish", choices=("original", "vivid"), default="original",
                        help="Optionally apply the Vivid SDR grade before interpolation")
    parser.add_argument("--crf", type=int, choices=range(52), metavar="0-51", default=15)
    parser.add_argument("--overwrite", action="store_true", help="Replace the output after successful encoding")
    args = parser.parse_args(argv)
    source, destination = args.input.resolve(), args.output.resolve()
    runtime = args.rife_dir.resolve()
    rife = runtime / ("rife-ncnn-vulkan.exe" if os.name == "nt" else "rife-ncnn-vulkan")
    model = runtime / "rife-v4.6"

    try:
        if not source.is_file():
            raise FileNotFoundError(f"Input video not found: {source}")
        if destination.suffix.lower() != ".mp4" or destination == source:
            raise ValueError("Choose a different .mp4 file for the output")
        if destination.exists() and (destination.samefile(source) or not args.overwrite):
            raise FileExistsError(f"Output already exists: {destination}")
        if not all(path.is_file() for path in (rife, model / "flownet.param", model / "flownet.bin")):
            raise FileNotFoundError(f"RIFE executable or rife-v4.6 model missing from {runtime}")

        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".rife-", dir=destination.parent) as temporary:
            work = Path(temporary)
            original, doubled = work / "original", work / "doubled"
            original.mkdir()
            doubled.mkdir()
            count, rate, sar, holds = extract_frames(source, original, args.finish == "vivid")
            print(f"Interpolating {count} frames from {rate} to {rate * 2} fps", flush=True)
            command = [str(rife), "-i", str(original), "-o", str(doubled), "-m", str(model), "-j", "2:1:2"]
            if args.uhd:
                command.append("-u")
            if args.gpu is not None:
                command.extend(["-g", str(args.gpu)])
            subprocess.run(command, cwd=runtime, check=True)
            restore_original_frames(original, doubled, count, holds)
            print(f"Encoding {count * 2} frames, with {len(holds)} held intervals", flush=True)
            output = work / "render.mp4"
            subprocess.run([
                "ffmpeg", "-hide_banner", "-loglevel", "warning", "-xerror",
                "-framerate", str(rate * 2), "-i", str(doubled / "%08d.png"), "-i", str(source),
                "-map", "0:v:0", "-map", "1:a?", "-map_metadata", "1",
                "-vf", f"scale=in_range=pc:out_range=tv:out_color_matrix=bt709,setsar={sar}",
                "-c:v", "libx264", "-preset", "fast", "-crf", str(args.crf), "-pix_fmt", "yuv420p",
                "-colorspace", "bt709", "-color_range", "tv", "-c:a", "copy", "-movflags", "+faststart", str(output),
            ], check=True)
            if args.overwrite:
                output.replace(destination)
            else:
                os.link(output, destination)
    except (OSError, ValueError, RuntimeError, av.error.FFmpegError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Saved {count * 2} frames at {rate * 2} fps to {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
