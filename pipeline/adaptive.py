"""Measure shots before applying subject-aware, source-based finishing."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from pathlib import Path

import av
import cv2
import numpy as np
from av.video.reformatter import VideoReformatter

from pipeline.portrait import PortraitFinisher, adjust_luma, estimate_flames, finish_flames
from pipeline.postprocess import multiscale_luma_correction, vivid_finish
from pipeline.timed_video import source_rgb


@dataclass(frozen=True)
class Shot:
    first_frame: int
    time: Fraction
    fill: float
    fire: float


@dataclass(frozen=True)
class ShotAnalysis:
    shots: list[Shot]
    flashes: frozenset[int]


def is_cut(previous: np.ndarray, current: np.ndarray) -> bool:
    change = cv2.absdiff(previous, current)
    return float(change.mean()) > 31 and float((change.max(axis=2) > 34).mean()) > 0.63


def _shot_profile(first_frame, time, subject_levels, warm_highlights) -> Shot:
    light = float(np.median(subject_levels)) if subject_levels else 0.58
    fire_area = float(np.median(warm_highlights)) if warm_highlights else 0
    fill = float(np.clip((0.58 - light) * 0.28, 0, 0.085))
    fire = float(np.clip((fire_area - 0.018) / 0.13, 0, 1))
    return Shot(first_frame, time, fill, fire)


def analyze_shots(
    source: Path, start: Fraction, duration: Fraction | None, matting: PortraitFinisher,
) -> ShotAnalysis:
    """Sample the source in display order and use robust statistics per shot."""
    shots = []
    flashes = set()
    converter = VideoReformatter()
    with av.open(str(source)) as clip:
        video = next((stream for stream in clip.streams.video
                      if not stream.disposition & stream.disposition.attached_pic), None)
        if video is None:
            raise ValueError("The input has no video stream")
        if video.codec_context.color_trc in (16, 18):
            raise ValueError("This restoration pipeline requires SDR footage")
        origin = min((s.start_time or 0) * s.time_base for s in (video, *clip.streams.audio))
        begin = origin + start
        end = begin + duration if duration is not None else None
        rate = video.guessed_rate or video.average_rate or Fraction(30)
        if start:
            clip.seek(int(begin * av.time_base), backward=True)
        video.thread_type = "AUTO"
        width = min(320, video.width)
        height = max(2, round(video.height * width / video.width))

        def samples():
            next_time = (video.start_time or 0) * video.time_base
            for frame in clip.decode(video):
                timestamp = frame.pts * frame.time_base if frame.pts is not None else next_time
                next_time = timestamp + 1 / rate
                if timestamp < begin:
                    continue
                if end is not None and timestamp >= end:
                    break
                rgb = source_rgb(frame, converter, width=width, height=height)
                rgb = np.rot90(rgb, (frame.rotation % 360) // 90)
                thumbnail = cv2.resize(rgb, (80, 42), interpolation=cv2.INTER_AREA)
                yield timestamp - origin, rgb, thumbnail

        frames = iter(samples())
        current = next(frames, None)
        if current is None:
            raise ValueError("No video frames found in the requested time range")
        first_frame, time = 0, current[0]
        subject_levels, warm_highlights = [], []
        previous = None
        matting.reset()

        def measure(rgb):
            alpha = matting.matte(rgb)
            if not np.isfinite(alpha).all():
                raise RuntimeError("Adaptive finish received an invalid person matte")
            image = rgb.astype(np.float32) / 255
            luma = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            subject = alpha > 0.85
            if subject.mean() >= 0.035:
                subject_levels.append(float(np.percentile(luma[subject], 64)))
            flame, _ = estimate_flames(image, alpha)
            warm_highlights.append(float(flame.mean()))

        for index, following in enumerate(chain(frames, (None,))):
            pts, rgb, thumbnail = current
            cut = previous is not None and is_cut(previous, thumbnail)
            flash = (cut and following is not None and is_cut(thumbnail, following[2])
                     and ((thumbnail.min(axis=2) >= 230).mean() >= 0.50
                          or not is_cut(previous, following[2])))
            if cut and not flash:
                shots.append(_shot_profile(first_frame, time, subject_levels, warm_highlights))
                first_frame, time = index, pts
                subject_levels, warm_highlights = [], []
                matting.reset()
            if flash:
                flashes.add(index)
            else:
                if (index - first_frame) % 5 == 0:
                    measure(rgb)
                previous = thumbnail
            current = following
        shots.append(_shot_profile(first_frame, time, subject_levels, warm_highlights))
    return ShotAnalysis(shots, frozenset(flashes))


class AdaptiveFinisher:
    """Apply stable shot settings with per-frame person and flame masks."""

    def __init__(self, matting: PortraitFinisher, analysis: ShotAnalysis, vivid: bool) -> None:
        self.matting = matting
        self.shots = iter(analysis.shots)
        self.flashes = analysis.flashes
        self.current = next(self.shots)
        self.upcoming = next(self.shots, None)
        self.frame_index = 0
        self.vivid = vivid
        matting.reset()

    def process(self, frame: np.ndarray) -> np.ndarray:
        index = self.frame_index
        self.frame_index += 1
        if index in self.flashes:
            return frame
        if self.upcoming is not None and index == self.upcoming.first_frame:
            self.current = self.upcoming
            self.upcoming = next(self.shots, None)
            self.matting.reset()
        height, width = frame.shape[:2]
        ratio = min(1, 640 / max(height, width))
        thumb = cv2.resize(frame, (max(1, round(width * ratio)), max(1, round(height * ratio))),
                           interpolation=cv2.INTER_AREA)
        matte = self.matting.matte(thumb)
        if not np.isfinite(matte).all():
            raise RuntimeError("Adaptive finish received an invalid person matte")

        image = frame.astype(np.float32) / 255
        luma = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        subject_matte = matte ** 2
        subject = cv2.resize(subject_matte, (width, height), interpolation=cv2.INTER_LINEAR)
        fill_mask = cv2.GaussianBlur(subject_matte, (0, 0), 2.2)
        fill_mask = cv2.resize(fill_mask, (width, height), interpolation=cv2.INTER_LINEAR)
        mids = np.clip((luma - 0.06) / 0.19, 0, 1) * np.clip((0.68 - luma) / 0.30, 0, 1)
        detail = multiscale_luma_correction(luma, 1.0)
        image = adjust_luma(image, detail * (0.65 + 0.69 * subject) + self.current.fill * mids * fill_mask)

        if self.current.fire:
            flame, _ = estimate_flames(thumb.astype(np.float32) / 255, matte)
            flame = cv2.resize(flame, (width, height), interpolation=cv2.INTER_LINEAR)
            if self.vivid:
                graded = vivid_finish(image)
                mix = 1 - (0.35 * self.current.fire) * flame
                image += (graded - image) * mix[:, :, None]
            image = finish_flames(image, flame, 0.85 * self.current.fire)
        elif self.vivid:
            image = vivid_finish(image)
        return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
