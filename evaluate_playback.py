"""Compare matched playback renders against a reference without buffering the clips."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import av
import cv2
import numpy as np


def evaluate(reference: Path, candidate: Path) -> dict[str, float | int | None]:
    pixels = frames = 0
    error_squared = edge_squared = temporal_squared = 0.0
    previous = None
    with av.open(str(reference)) as master, av.open(str(candidate)) as trial:
        master.streams.video[0].thread_type = "AUTO"
        trial.streams.video[0].thread_type = "AUTO"
        bitrate = trial.streams.video[0].bit_rate
        for expected, actual in zip(master.decode(video=0), trial.decode(video=0), strict=True):
            if (expected.width, expected.height) != (actual.width, actual.height):
                raise ValueError(f"{candidate.name} does not match the reference resolution")
            if expected.time is None or actual.time is None or abs(expected.time - actual.time) > 0.001:
                raise ValueError(f"{candidate.name} has a timestamp mismatch at frame {frames}")
            expected_luma = expected.to_ndarray(format="gray").astype(np.float32) / 255
            actual_luma = actual.to_ndarray(format="gray").astype(np.float32) / 255
            error = (actual_luma - expected_luma)[8:-8, 8:-8]
            if error.size == 0:
                raise ValueError("Frames must exceed 16 pixels on each side")
            gx = cv2.Sobel(error, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
            gy = cv2.Sobel(error, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
            error_squared += float(np.sum(error ** 2, dtype=np.float64))
            edge_squared += float(np.sum(gx ** 2 + gy ** 2, dtype=np.float64))
            if previous is not None:
                temporal_squared += float(np.sum((error - previous) ** 2, dtype=np.float64))
            previous = error
            pixels += error.size
            frames += 1
    if not frames:
        raise ValueError("No matched frames to evaluate")
    return {
        "frames": frames,
        "video_kbps": round(bitrate / 1000, 1) if bitrate else None,
        "luma_psnr_db": round(-10 * math.log10(max(error_squared / pixels, 1e-12)), 3),
        "edge_rmse": round(math.sqrt(edge_squared / pixels), 6),
        "temporal_rmse": round(math.sqrt(temporal_squared / (pixels - previous.size)), 6) if frames > 1 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args()
    scores = {candidate.name: evaluate(args.reference, candidate) for candidate in args.candidates}
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
