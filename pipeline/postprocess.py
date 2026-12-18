"""Aspect-correct resizing, source blending, and SDR finishing."""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import cv2
import numpy as np
import torch


_REC709_LUMA = np.array([[0.2126, 0.7152, 0.0722]], dtype=np.float32)
_DETAIL_NEIGHBORHOOD = np.ones((5, 5), dtype=np.uint8)
_DISPLAY_CURVE = np.interp(
    np.linspace(0, 1, 4096),
    [0, 0.025, 0.07, 0.15, 0.28, 0.46, 0.68, 0.86, 1],
    [0, 0.019, 0.061, 0.155, 0.323, 0.516, 0.726, 0.880, 1],
).astype(np.float32)
VIVID_POINTS = (
    (0, 0), (0.045, 0.037), (0.15, 0.132), (0.30, 0.295), (0.50, 0.562),
    (0.70, 0.782), (0.86, 0.914), (0.96, 0.975), (1, 1),
)
_VIVID_CURVE = np.interp(np.linspace(0, 1, 4096), *zip(*VIVID_POINTS)).astype(np.float32)


def merge_cinematic_detail(
    source: np.ndarray, prediction: np.ndarray, strength: float
) -> np.ndarray:
    """Accept model edge gains only where the source supports their direction."""
    luma = cv2.transform(source, _REC709_LUMA)
    band = luma - cv2.GaussianBlur(luma, (0, 0), sigmaX=2.1)
    correction = prediction - source
    neutral = cv2.transform(correction, _REC709_LUMA)
    low = cv2.GaussianBlur(neutral, (0, 0), sigmaX=2.1)
    direction = np.sign(band)
    matching = np.maximum((neutral - low) * direction, 0)
    limit = np.minimum(0.48 * np.abs(band), 0.029)
    detail = direction * np.minimum(matching, limit)
    shade = 0.22 * np.clip(low, -0.026, 0.026)
    chroma = cv2.GaussianBlur(correction - neutral[:, :, None], (0, 0), sigmaX=2.1)
    correction = (detail + shade)[:, :, None] + 0.15 * np.clip(chroma, -0.018, 0.018)
    return np.clip(source + strength * correction, 0, 1)


def cinematic_finish(image: np.ndarray, clarity_mask: np.ndarray | None = None) -> np.ndarray:
    """Shape the SDR tone curve and bring out mid-frequency contrast."""
    luma = cv2.transform(image, _REC709_LUMA)
    soft = cv2.GaussianBlur(luma, (0, 0), sigmaX=1.35)
    local = cv2.GaussianBlur(soft, (0, 0), sigmaX=4.2)
    fine = luma - soft
    fine = np.copysign(np.clip(np.abs(fine) - 0.003, 0, 0.035), fine)
    mids = np.clip(soft - local, -0.055, 0.055)
    graded = _DISPLAY_CURVE[np.rint(luma * 4095).astype(np.int32)]
    # Taper clarity toward black and peak white to protect intentional shadows
    # and avoid a hard outline around bright specular highlights.
    clarity = np.clip((luma - 0.035) / 0.12, 0, 1) * np.clip((1 - luma) / 0.17, 0, 1)
    if clarity_mask is not None:
        clarity *= clarity_mask
    graded = np.clip(graded + clarity * (0.38 * fine + 0.23 * mids), 0, 1)
    red, green, blue = cv2.split(image)
    brightest = cv2.max(cv2.max(red, green), blue)
    gain = np.minimum(graded / np.maximum(luma, 1e-6), 1 / np.maximum(brightest, 1e-6))
    return np.clip(image * gain[:, :, None], 0, 1)


def vivid_finish(image: np.ndarray) -> np.ndarray:
    """Increase SDR contrast and muted midtone chroma with highlight roll-off."""
    luma = cv2.transform(image, _REC709_LUMA)
    graded = _VIVID_CURVE[np.rint(luma * 4095).astype(np.int32)]
    red, green, blue = cv2.split(image)
    darkest = cv2.min(cv2.min(red, green), blue)
    brightest = cv2.max(cv2.max(red, green), blue)
    chroma_span = brightest - darkest

    # Leave near-neutral pixels alone and taper the boost in shadows,
    # highlights, and colors that are already strong.
    midtones = np.clip((luma - 0.06) / 0.20, 0, 1) * np.clip((0.94 - luma) / 0.22, 0, 1)
    color_weight = np.clip((chroma_span - 0.015) / 0.060, 0, 1) * np.clip((0.75 - chroma_span) / 0.56, 0, 1)
    gain = 1 + 0.32 * midtones * color_weight

    # Scale the color difference equally in each channel, with a shared
    # limit so saturated highlights keep their hue at the SDR gamut edge.
    gain = np.minimum(gain, graded / np.maximum(luma - darkest, 1e-6))
    gain = np.minimum(gain, (1 - graded) / np.maximum(brightest - luma, 1e-6))
    chroma = image - luma[:, :, None]
    return np.clip(graded[:, :, None] + gain[:, :, None] * chroma, 0, 1)


@lru_cache(maxsize=1)
def _vivid_rgb24_table() -> np.ndarray:
    """Cache the fixed SDR grade for direct application to 8-bit RGB."""
    levels = np.arange(256, dtype=np.float32) / 255
    table = np.empty((256, 256, 256, 3), dtype=np.uint8)
    colors = np.empty((256, 256, 3), dtype=np.float32)
    colors[:, :, 1] = levels[:, None]
    colors[:, :, 2] = levels[None, :]
    for red, value in enumerate(levels):
        colors[:, :, 0] = value
        table[red] = (255 * vivid_finish(colors) + 0.5).astype(np.uint8)
    return table


def vivid_rgb24(rgb: np.ndarray) -> np.ndarray:
    red, green, blue = cv2.split(rgb)
    return _vivid_rgb24_table()[red, green, blue]


def multiscale_luma_correction(luma: np.ndarray, strength: float) -> np.ndarray:
    """Boost existing fine edges and local texture while bounding overshoot."""
    fine_base = cv2.GaussianBlur(luma, (0, 0), sigmaX=0.95)
    fine = luma - fine_base
    mids = fine_base - cv2.GaussianBlur(fine_base, (0, 0), sigmaX=2.6)
    structure = cv2.blur(np.abs(mids), (5, 5))
    confidence = np.clip((structure - 0.0025) / 0.011, 0, 1)
    fine = np.copysign(np.clip(np.abs(fine) - 0.003, 0, 0.045), fine)
    delta = strength * confidence * (0.92 * fine + 0.62 * np.clip(mids, -0.046, 0.046))
    low = cv2.erode(luma, _DETAIL_NEIGHBORHOOD) - luma
    high = cv2.dilate(luma, _DETAIL_NEIGHBORHOOD) - luma
    return np.clip(delta, low, high)


def compute_target_dimensions(
    in_width: int,
    in_height: int,
    scale: int,
    target_height: int | None,
    sample_aspect_ratio: Fraction = Fraction(1),
) -> tuple[int, int]:
    """Compute even output dimensions from the source display aspect ratio."""
    height = target_height if target_height and target_height > 0 else in_height * scale
    out_h = height + height % 2
    exact_w = in_width * sample_aspect_ratio * out_h / in_height
    return max(2, round(exact_w / 2) * 2), out_h


def temporal_cleanup(
    current: np.ndarray, neighbors: tuple[np.ndarray, ...], strength: float
) -> np.ndarray:
    """Average adjacent pixels only where color and local structure stay similar."""
    if not neighbors or strength == 0:
        return current

    center = current.astype(np.float32)
    total = center.copy()
    weight_sum = np.ones(current.shape[:2], dtype=np.float32)
    kernel = np.ones((5, 5), dtype=np.uint8)
    for neighbor in neighbors:
        red, green, blue = cv2.split(cv2.absdiff(current, neighbor))
        difference = cv2.max(cv2.max(red, green), blue)
        # Ignore neighbors across hard cuts and exposure jumps.
        if np.mean(difference > 18) > 0.45:
            continue
        local_change = cv2.dilate(difference, kernel).astype(np.float32)
        weight = (strength / 2) * np.clip((12 - local_change) / 10, 0, 1)
        total += neighbor * weight[:, :, None]
        weight_sum += weight

    return np.rint(total / weight_sum[:, :, None]).astype(np.uint8)


class FramePostprocessor:
    """Blend at output resolution and apply bounded changes to luminance."""

    def __init__(
        self,
        scale: int,
        out_width: int,
        out_height: int,
        ai_strength: float = 1.0,
        grain_strength: float = 0.008,
        device: torch.device | None = None,
        seed: int | None = None,
        shadow_lift: float = 0.0,
        detail: float = 0.0,
        cinematic: bool = False,
        multiscale_detail: bool = False,
        vivid: bool = False,
    ) -> None:
        if not 0 <= ai_strength <= 1:
            raise ValueError("ai_strength must be in [0, 1]")
        if not 0 <= grain_strength:
            raise ValueError("grain_strength must be nonnegative")

        self.scale = scale
        self.out_width = out_width
        self.out_height = out_height
        self.ai_strength = ai_strength
        self.grain_strength = grain_strength
        self.device = device or torch.device("cpu")
        self.shadow_lift = shadow_lift
        self.detail = detail
        self.cinematic = cinematic
        self.multiscale_detail = multiscale_detail
        self.vivid = vivid
        self.rng = np.random.default_rng(seed)

    def _resize(self, rgb: np.ndarray, upscale_method: int) -> np.ndarray:
        height, width = rgb.shape[:2]
        if (width, height) == (self.out_width, self.out_height):
            return rgb
        method = cv2.INTER_AREA if (
            self.out_width <= width and self.out_height <= height
        ) else upscale_method
        return cv2.resize(rgb, (self.out_width, self.out_height), interpolation=method)

    def _resize_prediction(self, prediction: torch.Tensor) -> np.ndarray:
        height, width = prediction.shape[-2:]
        ratio_y, remainder_y = divmod(height, self.out_height)
        ratio_x, remainder_x = divmod(width, self.out_width)
        if (prediction.is_cuda and not (remainder_x or remainder_y)
                and min(ratio_x, ratio_y) >= 1 and max(ratio_x, ratio_y) > 1):
            # Exact integer area reduction matches the output-space area filter.
            # Do it before transferring the oversized prediction to the CPU.
            prediction = torch.nn.functional.avg_pool2d(prediction, (ratio_y, ratio_x))
        rgb = prediction[0].permute(1, 2, 0).contiguous().cpu().float().numpy()
        return self._resize(rgb, cv2.INTER_CUBIC)

    @torch.inference_mode()
    def render(
        self, src_rgb_u8: np.ndarray, ai_tensor: torch.Tensor | None = None
    ) -> np.ndarray:
        """Return contiguous RGB24 at the target dimensions."""
        if (self.vivid and ai_tensor is None and not (self.cinematic or self.shadow_lift or self.detail
                                                     or self.grain_strength)
                and src_rgb_u8.shape[:2] == (self.out_height, self.out_width)):
            return vivid_rgb24(src_rgb_u8)
        if ai_tensor is None or self.ai_strength < 1 or self.cinematic:
            source = self._resize(src_rgb_u8.astype(np.float32) / 255, cv2.INTER_LANCZOS4)
            np.clip(source, 0, 1, out=source)
        if ai_tensor is None or self.ai_strength == 0:
            image = source
        else:
            image = self._resize_prediction(ai_tensor)
            np.clip(image, 0, 1, out=image)
            if self.cinematic:
                image = merge_cinematic_detail(source, image, self.ai_strength)
            elif self.ai_strength < 1:
                image = cv2.addWeighted(source, 1 - self.ai_strength, image, self.ai_strength, 0)

        if self.cinematic:
            image = cinematic_finish(image)

        if self.shadow_lift or self.detail or self.grain_strength:
            luma = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            # The curve peaks in the shadows and anchors black and white.
            adjustment = (9.48 * self.shadow_lift) * luma * (1 - luma) ** 3
            if self.detail and self.multiscale_detail:
                adjustment += multiscale_luma_correction(luma, self.detail)
            elif self.detail:
                low_pass = cv2.GaussianBlur(luma, (0, 0), sigmaX=1.15)
                band = luma - low_pass
                magnitude = np.clip(np.abs(band) - 1.5 / 255, 0, 8 / 255)
                adjustment += self.detail * np.copysign(magnitude, band)
            if self.grain_strength:
                adjustment += self.rng.standard_normal(luma.shape, dtype=np.float32) * self.grain_strength

            # Apply the same delta to all channels and respect available headroom.
            red, green, blue = cv2.split(image)
            darkest = cv2.min(cv2.min(red, green), blue)
            brightest = cv2.max(cv2.max(red, green), blue)
            adjustment = np.clip(adjustment, -darkest, 1 - brightest)
            image = image + adjustment[:, :, None]

        if self.vivid:
            image = vivid_finish(image)

        return (image * 255 + 0.5).astype(np.uint8)

    def process(self, src_rgb_u8: np.ndarray, ai_tensor: torch.Tensor | None = None) -> bytes:
        """Return RGB24 bytes for callers using the FFmpeg pipe encoder."""
        return self.render(src_rgb_u8, ai_tensor).tobytes()
