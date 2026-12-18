"""Subject-aware lens blur and luma finishing for portrait shots."""

from __future__ import annotations

from functools import lru_cache
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import torch

from pipeline.postprocess import cinematic_finish


_LUMA = np.array([[0.2126, 0.7152, 0.0722]], dtype=np.float32)
_EDGE_GUARD = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_BOX_FEATHER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
_LOCAL_RANGE = np.ones((3, 3), dtype=np.uint8)
_SHARP_EDGE_GUARD = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
_FLAME_GUARD = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
_ENCODED = np.arange(256, dtype=np.float32) / 255
_TO_LIGHT = np.where(
    _ENCODED <= 0.04045, _ENCODED / 12.92, ((_ENCODED + 0.055) / 1.055) ** 2.4
)
_LIGHT_LEVELS = np.arange(65536, dtype=np.float32) / 65535
_TO_ENCODED = np.where(
    _LIGHT_LEVELS <= 0.0031308, 12.92 * _LIGHT_LEVELS,
    1.055 * _LIGHT_LEVELS ** (1 / 2.4) - 0.055,
)


@lru_cache(maxsize=8)
def _aperture(radius: int) -> np.ndarray:
    """Sample a circular aperture with a one-pixel soft boundary."""
    axis = np.arange(-radius - 1, radius + 2, dtype=np.float32)
    distance = np.hypot(axis[:, None], axis[None, :])
    disk = np.clip(radius + 0.5 - distance, 0, 1)
    return disk / disk.sum()


def _smoothstep(low: float, high: float, x: np.ndarray) -> np.ndarray:
    weight = np.clip((x - low) / (high - low), 0, 1)
    return weight * weight * (3 - 2 * weight)


def estimate_defocus(image: np.ndarray) -> np.ndarray:
    """Find soft edge neighborhoods using the gradient response to re-blurring."""
    luma = cv2.transform(image, _LUMA)
    base = cv2.GaussianBlur(luma, (0, 0), 0.85)
    wide = cv2.GaussianBlur(base, (0, 0), 3.4)

    def gradient(gray):
        gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0, scale=1 / 32)
        gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1, scale=1 / 32)
        return cv2.magnitude(gx, gy)

    near_grad, wide_grad = gradient(base), gradient(wide)
    near_energy = np.sqrt(cv2.GaussianBlur(near_grad ** 2, (0, 0), 7))
    wide_energy = np.sqrt(cv2.GaussianBlur(wide_grad ** 2, (0, 0), 7))
    ratio = wide_energy / np.maximum(near_energy, 1e-5)
    soft = _smoothstep(0.55, 0.84, ratio) * _smoothstep(0.001, 0.005, wide_energy)

    local_ratio = wide_grad / np.maximum(near_grad, 1e-5)
    crisp = _smoothstep(0.018, 0.042, near_grad) * (1 - _smoothstep(0.34, 0.55, local_ratio))
    guard = cv2.GaussianBlur(cv2.dilate(crisp, _SHARP_EDGE_GUARD), (0, 0), 2.5)
    return cv2.GaussianBlur(soft, (0, 0), 3.5) * (1 - guard)


def estimate_flames(image: np.ndarray, subject: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find substantial warm highlights and adjacent hot cores outside the subject."""
    red, green, blue = cv2.split(image)
    warm = _smoothstep(0.13, 0.35, red - blue) * _smoothstep(0.035, 0.16, green - blue)
    light = _smoothstep(0.50, 0.75, red) * _smoothstep(0.22, 0.48, green)
    seed = warm * light * (1 - subject) ** 2
    # A small orange object should not switch on the flame finish.
    if np.mean(seed) < 0.018:
        empty = np.zeros(subject.shape, dtype=np.float32)
        return empty, empty
    surrounding = cv2.dilate(seed, _FLAME_GUARD)
    core = _smoothstep(0.62, 0.86, blue) * _smoothstep(0.80, 0.96, red)
    flame = np.maximum(seed, surrounding * core * (1 - subject) ** 2)
    flame = cv2.GaussianBlur(flame, (0, 0), 1.3)
    protection = cv2.GaussianBlur(cv2.dilate(flame, _FLAME_GUARD), (0, 0), 3.3)
    return flame, np.clip(protection * 1.3, 0, 1)


def blur_background(
    frame: np.ndarray, alpha: np.ndarray, radius: int, defocus: np.ndarray | None = None,
) -> np.ndarray:
    """Blur estimated background pixels without pulling subject color into the blur."""
    if radius == 0:
        return frame
    protected = cv2.dilate(alpha, _EDGE_GUARD)
    guarded_alpha = np.maximum(alpha, cv2.GaussianBlur(protected, (0, 0), 1.1))
    coverage = (1 - protected) ** 2
    if defocus is not None:
        coverage *= defocus
    light = _TO_LIGHT[frame]

    colors_and_coverage = np.dstack((light * coverage[:, :, None], coverage))
    blurred = cv2.filter2D(colors_and_coverage, -1, _aperture(radius))
    weight = blurred[:, :, 3]
    backdrop = blurred[:, :, :3] / np.maximum(weight[:, :, None], 1e-5)
    # Soften transitions where the filter has too few visible background samples.
    mix = (1 - guarded_alpha) * np.clip(weight * 8, 0, 1)
    if defocus is not None:
        mix *= defocus
    light += (backdrop - light) * mix[:, :, None]
    encoded = _TO_ENCODED[np.rint(np.clip(light, 0, 1) * 65535).astype(np.uint16)]
    return np.rint(encoded * 255).astype(np.uint8)


def adjust_luma(image: np.ndarray, correction: np.ndarray) -> np.ndarray:
    """Apply a luma correction equally to all channels within their headroom."""
    red, green, blue = cv2.split(image)
    dark = cv2.min(cv2.min(red, green), blue)
    bright = cv2.max(cv2.max(red, green), blue)
    correction = np.clip(correction, -dark, 1 - bright)
    return image + correction[:, :, None]


def _subject_detail(image: np.ndarray, alpha: np.ndarray, strength: float) -> np.ndarray:
    """Gently reinforce spatial detail in the subject while bounding overshoot."""
    if strength == 0:
        return image
    luma = cv2.transform(image, _LUMA)
    near = cv2.GaussianBlur(luma, (0, 0), 0.9)
    broad = cv2.GaussianBlur(near, (0, 0), 2.0)
    fine = luma - near
    tempered = np.copysign(np.clip(np.abs(fine) - 0.0025, 0, 0.035), fine)
    local = np.clip(near - broad, -0.035, 0.035)
    delta = strength * (tempered + 0.4 * local) * alpha ** 2
    result = np.clip(luma + delta, cv2.erode(luma, _LOCAL_RANGE), cv2.dilate(luma, _LOCAL_RANGE))
    return adjust_luma(image, result - luma)


def finish_flames(image: np.ndarray, flame: np.ndarray, strength: float) -> np.ndarray:
    """Increase separation in recorded flame detail with a soft highlight roll-off."""
    if strength == 0:
        return image
    luma = cv2.transform(image, _LUMA)
    coarse = cv2.GaussianBlur(luma, (0, 0), 4.0)
    detail = np.clip(luma - coarse, -0.050, 0.050)
    rolloff = 1 - _smoothstep(0.68, 0.96, luma)
    lift = 0.045 * _smoothstep(0.12, 0.46, luma) * rolloff
    return adjust_luma(image, strength * flame * (lift + 0.85 * detail * rolloff))


def read_graphic_mask(
    source: Path, start: Fraction, duration: Fraction | None, boxes: list[list[int]],
) -> np.ndarray | None:
    """Isolate persistent light graphics inside the nominated rectangles."""
    if not boxes:
        return None
    samples = [[] for _ in boxes]
    window = min(duration, Fraction(12, 5)) if duration else Fraction(12, 5)
    shape = None
    bright_stroke_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    with av.open(str(source)) as clip:
        video = next((stream for stream in clip.streams.video
                      if not stream.disposition & stream.disposition.attached_pic), None)
        if video is None:
            raise ValueError("The input has no video stream")
        origin = min(
            (stream.start_time or 0) * stream.time_base
            for stream in (video, *clip.streams.audio)
        )
        begin = origin + start
        next_sample = begin
        if start:
            clip.seek(int(begin * av.time_base), backward=True)
        for frame in clip.decode(video):
            if frame.pts is None:
                continue
            pts = frame.pts * frame.time_base
            if pts >= begin + window or len(samples[0]) >= 16:
                break
            if pts < next_sample:
                continue
            next_sample += window / 16
            gray = np.rot90(frame.to_ndarray(format="gray"), (frame.rotation % 360) // 90)
            shape = gray.shape
            for values, (x, y, width, height) in zip(samples, boxes):
                roi = gray[y:y + height, x:x + width].astype(np.float32) / 255
                if roi.size == 0:
                    raise ValueError("A protected box is outside the source frame")
                surround = cv2.morphologyEx(roi, cv2.MORPH_OPEN, bright_stroke_kernel)
                values.append(np.clip((roi - surround) / np.maximum(1 - surround, 0.15), 0, 1))
    if shape is None:
        return None
    mask = np.zeros(shape, dtype=np.float32)
    for values, (x, y, width, height) in zip(samples, boxes):
        stable = np.percentile(np.stack(values), 30, axis=0).astype(np.float32)
        strokes = np.clip((stable - 0.035) / 0.075, 0, 1)
        # Feather each letter or shape instead of leaving an unblurred rectangle.
        soft = cv2.GaussianBlur(cv2.dilate(strokes, _BOX_FEATHER), (0, 0), 1.8)
        mask[y:y + height, x:x + width] = np.maximum(strokes, soft)
    return mask


class PortraitFinisher:
    """Track a human matte across a shot and composite a softer background."""

    def __init__(
        self, weights: Path, device: str, radius: int, detail: float, cinematic: bool,
        graphic_mask: np.ndarray | None = None, flame_detail: float = 0,
    ) -> None:
        if not weights.is_file():
            raise FileNotFoundError(f"Portrait matting weights not found: {weights}")
        self.device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )
        self.model = torch.jit.load(str(weights), map_location=self.device).eval()
        self.radius = radius
        self.detail = detail
        self.cinematic = cinematic
        self.graphic_mask = graphic_mask
        self.flame_detail = flame_detail
        self.state = [None] * 4
        self.last_thumbnail: np.ndarray | None = None
        self.last_defocus: np.ndarray | None = None

    def reset(self) -> None:
        self.state = [None] * 4
        self.last_thumbnail = None
        self.last_defocus = None

    @torch.inference_mode()
    def matte(self, frame: np.ndarray) -> np.ndarray:
        thumbnail = cv2.resize(frame, (48, 32), interpolation=cv2.INTER_AREA)
        if self.last_thumbnail is not None and cv2.absdiff(thumbnail, self.last_thumbnail).mean() > 33:
            self.state = [None] * 4
            self.last_defocus = None
        self.last_thumbnail = thumbnail
        tensor = torch.from_numpy(np.ascontiguousarray(frame))
        tensor = tensor.to(device=self.device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255
        ratio = min(1.0, 512 / max(frame.shape[:2]))
        _, alpha, *state = self.model(tensor, *self.state, ratio)
        self.state = state
        return np.clip(alpha[0, 0].cpu().numpy(), 0, 1)

    def process(self, frame: np.ndarray) -> np.ndarray:
        alpha = self.matte(frame)
        if not np.isfinite(alpha).all():
            raise RuntimeError("Portrait matte contains invalid values")
        has_subject = alpha.mean() >= 0.015
        if not has_subject and not self.flame_detail:
            return frame
        keep_graphic = self.graphic_mask
        if keep_graphic is not None and keep_graphic.shape != alpha.shape:
            keep_graphic = cv2.resize(keep_graphic, (alpha.shape[1], alpha.shape[0]))
        original = frame.astype(np.float32) / 255
        flame, fire_guard = estimate_flames(original, alpha)
        foreground = np.maximum(alpha, keep_graphic) if keep_graphic is not None else alpha
        foreground = np.maximum(foreground, fire_guard)
        if has_subject and self.radius:
            gate = estimate_defocus(original)
            if self.last_defocus is not None and self.last_defocus.shape == gate.shape:
                # Require successive evidence to increase blur, but protect a
                # newly sharp area immediately.
                gate = np.minimum(gate, 0.65 * self.last_defocus + 0.35 * gate)
            self.last_defocus = gate
            blurred = blur_background(frame, foreground, self.radius, gate)
            image = _subject_detail(blurred.astype(np.float32) / 255, alpha, self.detail)
        else:
            self.last_defocus = None
            image = _subject_detail(original, alpha, self.detail) if has_subject else original
        if self.cinematic:
            grade = cinematic_finish(image, clarity_mask=alpha)
            image = cv2.addWeighted(image, 0.30, grade, 0.70, 0)
        image = finish_flames(image, flame, self.flame_detail)
        if keep_graphic is not None:
            image += (frame.astype(np.float32) / 255 - image) * keep_graphic[:, :, None]
        return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
