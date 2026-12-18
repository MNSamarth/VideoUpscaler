"""Regularized native-resolution luminance deconvolution."""

from functools import lru_cache

import cv2
import numpy as np


_REC709 = np.array([[0.2126, 0.7152, 0.0722]], dtype=np.float32)
_NEIGHBORHOOD = np.ones((3, 3), dtype=np.uint8)
_PAD = 24


@lru_cache(maxsize=2)
def _focus_response(height: int, width: int, sigma: float) -> np.ndarray:
    y = np.fft.fftfreq(height).astype(np.float32)
    x = np.fft.fftfreq(width).astype(np.float32)
    mtf = np.exp(-2 * np.pi ** 2 * sigma ** 2 * (y[:, None] ** 2 + x ** 2))
    regularization = 0.07
    inverse = (1 + regularization) * mtf / (mtf ** 2 + regularization)
    # Preserve frequencies where the blur model has too little support for
    # reliable inversion. This filter is for focus correction, not denoising.
    return np.maximum(inverse, 1).astype(np.float32)


def deconvolve_luminance(frame: np.ndarray, sigma: float) -> np.ndarray:
    """Undo part of a Gaussian blur while bounding overshoot and preserving chroma."""
    if not 0.35 <= sigma <= 2:
        raise ValueError("Blur sigma must be in [0.35, 2] source pixels")
    rgb = frame.astype(np.float32) / 255
    luma = cv2.transform(rgb, _REC709)
    height, width = luma.shape
    canvas_h = cv2.getOptimalDFTSize(height + 2 * _PAD)
    canvas_w = cv2.getOptimalDFTSize(width + 2 * _PAD)
    padded = cv2.copyMakeBorder(
        luma, _PAD, canvas_h - height - _PAD, _PAD, canvas_w - width - _PAD,
        cv2.BORDER_REFLECT_101,
    )
    spectrum = cv2.dft(padded, flags=cv2.DFT_COMPLEX_OUTPUT)
    spectrum *= _focus_response(canvas_h, canvas_w, sigma)[:, :, None]
    restored = cv2.idft(spectrum, flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
    restored = restored[_PAD:_PAD + height, _PAD:_PAD + width]

    # Attenuate tiny corrections in flat areas, where codec noise outnumbers
    # useful edges. Local extrema constrain the bright and dark ringing lobes.
    band = luma - cv2.GaussianBlur(luma, (0, 0), sigmaX=1.2)
    confidence = np.clip((cv2.blur(np.abs(band), (5, 5)) - 0.0015) / 0.012, 0, 1)
    delta = np.clip(restored - luma, -0.065, 0.065) * confidence
    low = cv2.erode(luma, _NEIGHBORHOOD)
    high = cv2.dilate(luma, _NEIGHBORHOOD)
    focused = np.clip(luma + delta, low, high)
    red, green, blue = cv2.split(rgb)
    floor = cv2.min(cv2.min(red, green), blue)
    ceiling = cv2.max(cv2.max(red, green), blue)
    correction = np.clip(focused - luma, -floor, 1 - ceiling)
    return np.rint((rgb + correction[:, :, None]) * 255).astype(np.uint8)
