"""Compare restoration methods against known reference frames from a local clip."""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import av
import cv2
import numpy as np
import torch

from pipeline.realbasicvsr import VideoRestorer
from pipeline.restorer import TiledRestorer
from pipeline.deconvolution import deconvolve_luminance


def reference_frames(path: Path, start: float, count: int, crop: list[int]) -> list[np.ndarray]:
    x, y, width, height = crop
    if min(x, y) < 0 or min(width, height) < 64 or width % 4 or height % 4:
        raise ValueError("Crop needs a nonnegative origin and dimensions divisible by four, at least 64")
    frames = []
    with av.open(str(path)) as video:
        video.seek(round(start * av.time_base), backward=True)
        for frame in video.decode(video=0):
            if frame.time is None or frame.time < start:
                continue
            if x + width > frame.width or y + height > frame.height:
                raise ValueError("Crop falls outside the video frame")
            rgb = frame.to_ndarray(format="rgb24")
            frames.append(np.ascontiguousarray(rgb[y:y + height, x:x + width]))
            if len(frames) >= count:
                return frames
    raise ValueError(f"Need {count} frames from the requested position. Found {len(frames)}.")


def camera_blur(image: np.ndarray) -> np.ndarray:
    # An equal exposure along a short diagonal motion path.
    kernel = np.eye(5, dtype=np.float32) / 5
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT_101)


def compressed_half_scale(frames: list[np.ndarray]) -> list[np.ndarray]:
    """Create a repeatable synthetic x2 resolution loss and AVC encode."""
    buffer = io.BytesIO()
    height, width = frames[0].shape[:2]
    with av.open(buffer, mode="w", format="mp4") as video:
        stream = video.add_stream("libx264", rate=30)
        stream.width, stream.height = width // 2, height // 2
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "25", "preset": "fast"}
        for i, frame in enumerate(frames):
            resized = cv2.resize(frame, (stream.width, stream.height), interpolation=cv2.INTER_AREA)
            encoded = av.VideoFrame.from_ndarray(resized, format="rgb24")
            encoded.pts = i
            for packet in stream.encode(encoded):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)
    buffer.seek(0)
    with av.open(buffer) as video:
        return [frame.to_ndarray(format="rgb24") for frame in video.decode(video=0)]


def resize(image: np.ndarray, dimensions: tuple[int, int]) -> np.ndarray:
    height, width = image.shape[:2]
    if (width, height) == dimensions:
        return image
    method = cv2.INTER_AREA if width > dimensions[0] and height > dimensions[1] else cv2.INTER_LANCZOS4
    return cv2.resize(image, dimensions, interpolation=method)


def evaluate(reference: list[np.ndarray], candidate: list[np.ndarray]) -> dict[str, float]:
    """Measure luma accuracy and gradient error against the reference crop."""
    errors, gradient_errors = [], []
    if len(reference) != len(candidate) or not reference:
        raise ValueError("Reference and candidate must have the same nonzero frame count")
    for expected, actual in zip(reference, candidate):
        ref = cv2.cvtColor(expected, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        pred = cv2.cvtColor(actual, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        delta = (pred - ref)[12:-12, 12:-12]
        errors.append(float(np.mean(delta ** 2)))
        gx = cv2.Sobel(delta, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
        gy = cv2.Sobel(delta, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
        gradient_errors.append(float(np.mean(gx ** 2 + gy ** 2)))
    return {
        "psnr_db": round(-10 * np.log10(max(np.mean(errors), 1e-12)), 3),
        "edge_rmse": round(float(np.sqrt(np.mean(gradient_errors))), 6),
    }


def tensor_image(prediction: torch.Tensor) -> np.ndarray:
    rgb = prediction[0].permute(1, 2, 0).float().contiguous().cpu().numpy()
    return np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def benchmark(clip: Path, start: float, crop: list[int], frames: int, device: str, include_temporal: bool):
    reference = reference_frames(clip, start, frames, crop)
    dims = (crop[2], crop[3])
    models = Path(__file__).resolve().parent / "models"
    deblur = TiledRestorer(models / "NAFNet-GoPro-width32.pth", device=device, fp16=False, tile_size=0)
    results = {}
    for label, degraded in {
        "motion_blur_native": [camera_blur(frame) for frame in reference],
        "focus_blur_native": [cv2.GaussianBlur(frame, (0, 0), 0.9) for frame in reference],
        "half_scale_avc": compressed_half_scale(reference),
    }.items():
        baseline = [resize(frame, dims) for frame in degraded]
        start_time = time.perf_counter()
        deblurred = [tensor_image(deblur.restore_frame(frame)) for frame in degraded]
        seconds = round(time.perf_counter() - start_time, 2)
        candidates = {"lanczos": evaluate(reference, baseline)}
        for sigma in (0.65, 0.90, 1.15):
            restored = [resize(deconvolve_luminance(frame, sigma), dims) for frame in degraded]
            candidates[f"deconvolve_{sigma:.2f}"] = evaluate(reference, restored)
        for share in (0.50, 0.75, 1.0):
            restored = [
                resize(cv2.addWeighted(src, 1 - share, pred, share, 0), dims)
                for src, pred in zip(degraded, deblurred)
            ]
            candidates[f"nafnet_{share:.2f}"] = evaluate(reference, restored)
        results[label] = {"scores": candidates, "nafnet_seconds": seconds}

    if include_temporal:
        del deblur
        if device == "cuda":
            torch.cuda.empty_cache()
        temporal = VideoRestorer(models / "RealBasicVSR-nogan.pth", device, False, 0, 32)
        degraded = compressed_half_scale(reference)
        for name, rows in (("realbasicvsr_full_reconstruction", 0), ("realbasicvsr_strips", 32)):
            temporal.model.basicvsr.reconstruction_rows = rows
            if device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            start_time = time.perf_counter()
            prediction = temporal.restore(degraded, range(len(degraded)))
            images = [resize(tensor_image(frame), dims) for frame in prediction]
            metrics = evaluate(reference, images)
            metrics["seconds"] = round(time.perf_counter() - start_time, 2)
            if device == "cuda":
                metrics["peak_cuda_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            results["half_scale_avc"]["scores"][name] = metrics
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--crop", type=int, nargs=4, metavar="PIXELS", required=True,
                        help="Crop as x y width height")
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--include-temporal", action="store_true")
    args = parser.parse_args()
    if args.start < 0 or args.frames < 1:
        parser.error("Use a nonnegative start and at least one frame")
    measurements = benchmark(args.clip, args.start, args.crop, args.frames, args.device, args.include_temporal)
    print(json.dumps(measurements, indent=2))


if __name__ == "__main__":
    main()
