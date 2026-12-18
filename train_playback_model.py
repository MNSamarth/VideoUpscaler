"""Train a local playback shader from synchronized low and high resolution clips."""

from __future__ import annotations

import argparse
from pathlib import Path

import av
import numpy as np
import torch
from torch.nn import functional as F

from pipeline.playback_model import PlaybackModel, export_shader


def luma(frame: av.VideoFrame) -> np.ndarray:
    if frame.format.name != "yuv420p":
        raise ValueError("Training pairs must use 8-bit yuv420p")
    plane = frame.planes[0]
    return np.frombuffer(plane, dtype=np.uint8).reshape(plane.height, plane.line_size)[:, :plane.width].copy()


def read_pair(low: Path, high: Path, stride: int) -> list[tuple[np.ndarray, np.ndarray]]:
    samples = []
    with av.open(str(low)) as low_clip, av.open(str(high)) as high_clip:
        streams = (low_clip.streams.video[0], high_clip.streams.video[0])
        for stream in streams:
            stream.thread_type = "AUTO"
        low_frames, high_frames = low_clip.decode(streams[0]), high_clip.decode(streams[1])
        for index, (small, large) in enumerate(zip(low_frames, high_frames, strict=True)):
            if not (small.time is not None and large.time is not None and abs(small.time - large.time) <= 0.001):
                raise ValueError(f"Training timestamps differ at frame {index} of {low.name} and {high.name}")
            if (small.width * 2, small.height * 2) != (large.width, large.height):
                raise ValueError("The high resolution training clip must be exactly 2x the low clip")
            if index % stride == 0:
                samples.append((luma(small), luma(large)))
    if not samples:
        raise ValueError(f"No training frames found in {low.name} and {high.name}")
    return samples


def sample_batch(samples, random: np.random.Generator, patch: int, size: int, device: torch.device):
    low = np.empty((size, 1, patch, patch), dtype=np.uint8)
    high = np.empty((size, 1, patch * 2, patch * 2), dtype=np.uint8)
    for index, sample in enumerate(random.integers(len(samples), size=size)):
        source, reference = samples[sample]
        y = random.integers(source.shape[0] - patch + 1)
        x = random.integers(source.shape[1] - patch + 1)
        low[index, 0] = source[y:y + patch, x:x + patch]
        high[index, 0] = reference[2 * y:2 * (y + patch), 2 * x:2 * (x + patch)]
    return tuple(torch.from_numpy(batch).to(device=device, dtype=torch.float32) / 255 for batch in (low, high))


def objective(prediction: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    # Loss skips the padded training patch boundary. Inference uses context
    # from neighboring pixels throughout the real frame.
    error = (prediction - reference)[:, :, 6:-6, 6:-6]
    edge = error.diff(dim=2).abs().mean() + error.diff(dim=3).abs().mean()
    return error.abs().mean() + 0.12 * edge


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output mpv/libplacebo shader")
    parser.add_argument("--pair", nargs=2, action="append", type=Path, required=True, metavar=("LOW", "HIGH"))
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    torch.manual_seed(7)
    random = np.random.default_rng(7)
    samples = []
    for low, high in args.pair:
        pairs = read_pair(low, high, stride=6)
        samples.extend(pairs)
        print(f"Loaded {len(pairs)} frame pairs from {low.name}", flush=True)
    if min(min(source.shape) for source, _ in samples) < 24:
        parser.error("Training frames must be at least 24 pixels wide and high at low resolution")

    model = PlaybackModel().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0015)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=0.0001)
    print(f"Training {sum(weight.numel() for weight in model.parameters())} weights on {device}", flush=True)
    for step in range(args.steps):
        low, high = sample_batch(samples, random, 24, 32, device)
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model(low.contiguous(memory_format=torch.channels_last)), high)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 300 == 0 or step + 1 == args.steps:
            print(f"Step {step + 1}/{args.steps}: loss={loss.item():.5f}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_shader(model, args.output)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
