"""Timestamped video rendering and audio remuxing with PyAV."""

from __future__ import annotations

import os
from fractions import Fraction
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable

import av
import numpy as np
from av.video.reformatter import Colorspace, VideoReformatter

from pipeline.postprocess import compute_target_dimensions, temporal_cleanup
from pipeline.temporal_windows import TemporalWindows


# AVColorSpace values for matrices supported by libswscale.
YCbCr_MATRICES = {
    1: Colorspace.ITU709,
    4: Colorspace.FCC,
    5: Colorspace.ITU601,
    6: Colorspace.ITU601,
    7: Colorspace.SMPTE240M,
    9: 9,  # BT.2020 non-constant luminance in libswscale
}


def _stream_start(stream: av.stream.Stream) -> Fraction:
    return (stream.start_time or 0) * stream.time_base


def source_rgb(frame, converter: VideoReformatter, **dimensions) -> np.ndarray:
    """Convert source frames consistently for analysis and rendering."""
    matrix = YCbCr_MATRICES.get(frame.colorspace)
    if matrix is None:
        matrix = Colorspace.ITU601 if frame.height <= 576 else Colorspace.ITU709
    return converter.reformat(
        frame, format="rgb24", src_colorspace=matrix,
        src_color_range="JPEG" if frame.color_range == 2 or frame.format.is_rgb else "MPEG",
        dst_color_range="JPEG", **dimensions,
    ).to_ndarray()


def render_video(
    source_path: Path,
    output_path: Path,
    make_processor: Callable[[int, int], Callable[[np.ndarray], np.ndarray]] | None,
    *,
    scale: int,
    target_height: int | Callable[[int], int],
    start: Fraction,
    duration: Fraction | None,
    temporal: float,
    crf: int,
    preset: str,
    overwrite: bool,
    make_windows: Callable[[int, int], TemporalWindows] | None = None,
) -> int:
    """Render to a temporary sibling and publish only after muxing succeeds."""
    if make_processor is None and make_windows is None:
        raise ValueError("A frame or sequence processor is required")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=output_path.parent, prefix=f".{output_path.stem}-",
        suffix=output_path.suffix, delete=False,
    ) as temp:
        temp_path = Path(temp.name)
    try:
        with av.open(str(source_path)) as source, av.open(
            str(temp_path), "w", options={"movflags": "+faststart"}
            if output_path.suffix.lower() in {".mp4", ".mov"} else {}
        ) as output:
            video = next((stream for stream in source.streams.video
                          if not stream.disposition & stream.disposition.attached_pic), None)
            if video is None:
                raise ValueError("The input has no video stream")
            if video.codec_context.color_trc in (16, 18):
                raise ValueError("This restoration pipeline requires SDR footage")
            audio = tuple(source.streams.audio)
            origin = min(_stream_start(stream) for stream in (video, *audio))
            begin = origin + start
            end = begin + duration if duration is not None else None
            if start:
                source.seek(int(begin * av.time_base), backward=True)

            video.thread_type = "AUTO"
            frames = _render_packets(
                source, output, video, audio, make_processor,
                scale, target_height, begin, end, bool(start), temporal, crf, preset, make_windows,
            )
        if frames == 0:
            raise ValueError("No video frames found in the requested time range")
        if overwrite:
            temp_path.replace(output_path)
        elif os.name == "nt":
            temp_path.rename(output_path)
        else:
            os.link(temp_path, output_path)
        return frames
    finally:
        temp_path.unlink(missing_ok=True)


def _render_packets(
    source, output, video, audio, make_processor, scale, target_height,
    begin, end, seeking, temporal, crf, preset, make_windows,
) -> int:
    output.metadata.update(source.metadata)
    # Matroska audio and MOV edit lists can begin before the first video frame.
    # Keep the same timeline origin for both streams.
    output_audio = {stream.index: output.add_stream_from_template(stream) for stream in audio}
    input_converter = VideoReformatter()
    output_converter = VideoReformatter()
    rate = video.guessed_rate or video.average_rate or Fraction(30)
    # Subdivide source ticks so duplicate timestamps can be nudged without
    # rounding ordinary frame times or moving them by a full source tick.
    time_base = video.time_base / max(1, ceil(video.time_base * 90000))
    output_video = None
    process = None
    windows = None
    previous, pending = None, None
    previous_pts = None
    next_time = _stream_start(video)
    count = 0
    audio_done = set()
    initial_audio = []

    def emit(rgb, timestamp):
        nonlocal count, previous_pts
        encoded = av.VideoFrame.from_ndarray(rgb, "rgb24")
        encoded = output_converter.reformat(
            encoded, format="yuv420p", dst_colorspace=Colorspace.ITU709,
            src_color_range="JPEG", dst_color_range="MPEG",
        )
        encoded.pts = round((timestamp - begin) / time_base)
        if previous_pts is not None:
            encoded.pts = max(encoded.pts, previous_pts + 1)
        encoded.time_base = time_base
        previous_pts = encoded.pts
        for packet in output_video.encode(encoded):
            output.mux(packet)
        count += 1

    def emit_frame(frame, timestamp, neighbors):
        emit(process(temporal_cleanup(frame, neighbors, temporal)), timestamp)

    video_done = False
    for packet in source.demux(video, *audio):
        if packet.stream.index in output_audio:
            if packet.dts is None or packet.stream.index in audio_done:
                continue
            stream_index = packet.stream.index
            timestamp = (packet.pts if packet.pts is not None else packet.dts) * packet.time_base
            if seeking and timestamp < begin:
                continue
            if end is not None and timestamp >= end:
                audio_done.add(stream_index)
            else:
                # Reassignment can change PyAV's inferred packet time base.
                audio_time_base = packet.time_base
                shift = round(begin / audio_time_base)
                if packet.pts is not None:
                    packet.pts -= shift
                packet.dts -= shift
                packet.stream = output_audio[stream_index]
                packet.time_base = audio_time_base
                if output_video is None:
                    initial_audio.append(packet)
                else:
                    output.mux(packet)
        elif not video_done:
            for frame in packet.decode():
                timestamp = frame.pts * frame.time_base if frame.pts is not None else next_time
                next_time = timestamp + 1 / rate
                if timestamp < begin:
                    continue
                if end is not None and timestamp >= end:
                    video_done = True
                    break
                rgb = source_rgb(frame, input_converter)
                if output_video is None:
                    sar = video.sample_aspect_ratio or Fraction(1)
                    rotation = frame.rotation % 360
                    if rotation % 90:
                        raise ValueError(f"Unsupported display rotation: {rotation} degrees")
                    if rotation in (90, 270):
                        sar = 1 / sar
                    height, width = rgb.shape[:2]
                    if rotation in (90, 270):
                        width, height = height, width
                    requested_height = target_height(height) if callable(target_height) else target_height
                    out_w, out_h = compute_target_dimensions(width, height, scale, requested_height, sar)
                    if make_windows is not None:
                        windows = make_windows(out_w, out_h)
                    else:
                        process = make_processor(out_w, out_h)
                    output_video = output.add_stream("libx264", rate=rate)
                    output_video.width, output_video.height = out_w, out_h
                    output_video.pix_fmt = "yuv420p"
                    output_video.sample_aspect_ratio = Fraction(1)
                    output_video.time_base = output_video.codec_context.time_base = time_base
                    output_video.codec_context.colorspace = 1
                    output_video.codec_context.color_range = 1
                    output_video.codec_context.color_primaries = video.codec_context.color_primaries
                    output_video.codec_context.color_trc = video.codec_context.color_trc
                    output_video.options = {"crf": str(crf), "preset": preset}
                    output.start_encoding()
                    for audio_packet in initial_audio:
                        output.mux(audio_packet)
                    initial_audio.clear()
                if rotation:
                    rgb = np.ascontiguousarray(np.rot90(rgb, rotation // 90))
                if windows is not None:
                    for restored, pts in windows.push(rgb, timestamp):
                        emit(restored, pts)
                else:
                    if pending is not None:
                        neighbors = (rgb,) if previous is None else (previous, rgb)
                        emit_frame(*pending, neighbors)
                        previous = pending[0]
                    pending = (rgb, timestamp)

        if video_done and len(audio_done) == len(audio):
            break

    if windows is not None:
        for restored, pts in windows.finish():
            emit(restored, pts)
    elif pending is not None:
        emit_frame(*pending, () if previous is None else (previous,))
    if count:
        for packet in output_video.encode():
            output.mux(packet)
    return count
