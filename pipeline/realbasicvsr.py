"""PyTorch inference for the OpenMMLab RealBasicVSR x4 checkpoints.

Architecture adapted from MMagic's RealBasicVSRNet and BasicVSRNet.
Copyright (c) OpenMMLab. Licensed under Apache-2.0. See LICENSE.openmmlab.
"""

from __future__ import annotations

from math import ceil
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _conv(in_channels: int, out_channels: int, size: int = 3) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, size, padding=size // 2)


def _warp(features: torch.Tensor, flow: torch.Tensor, padding: str = "zeros") -> torch.Tensor:
    height, width = flow.shape[-2:]
    x = torch.arange(width, device=flow.device, dtype=torch.float32)
    y = torch.arange(height, device=flow.device, dtype=torch.float32)
    gx = (x + flow[:, 0]) * (2 / max(1, width - 1)) - 1
    gy = (y[:, None] + flow[:, 1]) * (2 / max(1, height - 1)) - 1
    grid = torch.stack((gx, gy), dim=-1)
    return F.grid_sample(features.float(), grid, padding_mode=padding, align_corners=True).to(features.dtype)


class _ResidualBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = _conv(64, 64)
        self.conv2 = _conv(64, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.relu(self.conv1(x), inplace=True))


class _ResidualStack(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.main = nn.Sequential(
            _conv(in_channels, 64), nn.LeakyReLU(0.1, inplace=True),
            nn.Sequential(*(_ResidualBlock() for _ in range(20))),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x)


class _Upscale(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.upsample_conv = _conv(64, 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.pixel_shuffle(self.upsample_conv(x), 2)


class _FlowConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = _conv(in_channels, out_channels, 7)
        self.activation = nn.ReLU(inplace=True) if out_channels != 2 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.conv(x))


class _FlowLevel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        channels = (8, 32, 64, 32, 16, 2)
        self.basic_module = nn.Sequential(*(
            _FlowConv(left, right) for left, right in zip(channels, channels[1:])
        ))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.basic_module(x)


class _SPyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.basic_module = nn.ModuleList(_FlowLevel() for _ in range(6))
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def _pyramid(self, image: torch.Tensor, shape: tuple[int, int]) -> list[torch.Tensor]:
        resized = F.interpolate(image.float(), size=shape, mode="bilinear", align_corners=False)
        scales = [(resized - self.mean) / self.std]
        for _ in range(5):
            scales.append(F.avg_pool2d(scales[-1], 2))
        return scales[::-1]

    def forward(self, reference: torch.Tensor, neighbor: torch.Tensor) -> torch.Tensor:
        height, width = reference.shape[-2:]
        padded_h, padded_w = ceil(height / 32) * 32, ceil(width / 32) * 32
        ref_pyramid = self._pyramid(reference, (padded_h, padded_w))
        neighbor_pyramid = self._pyramid(neighbor, (padded_h, padded_w))
        flow = reference.new_zeros((len(reference), 2, padded_h // 32, padded_w // 32), dtype=torch.float32)
        for level, (ref, near, refine) in enumerate(zip(ref_pyramid, neighbor_pyramid, self.basic_module)):
            if level:
                flow = F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=True) * 2
            warped = _warp(near, flow, "border")
            flow = flow + refine(torch.cat((ref, warped, flow), dim=1).contiguous(memory_format=torch.channels_last))
        flow = F.interpolate(flow, size=(height, width), mode="bilinear", align_corners=False)
        flow[:, 0] *= width / padded_w
        flow[:, 1] *= height / padded_h
        return flow


class _BasicVSR(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.spynet = _SPyNet()
        self.backward_resblocks = _ResidualStack(67)
        self.forward_resblocks = _ResidualStack(67)
        self.fusion = _conv(128, 64, 1)
        self.upsample1 = _Upscale()
        self.upsample2 = _Upscale()
        self.conv_hr = _conv(64, 64)
        self.conv_last = _conv(64, 3)
        self.reconstruction_rows = 64

    def _reconstruct(self, frame: torch.Tensor, forward: torch.Tensor, backward: torch.Tensor) -> torch.Tensor:
        features = torch.cat((backward, forward), dim=1)
        for layer in (self.fusion, self.upsample1, self.upsample2, self.conv_hr):
            features = F.leaky_relu(layer(features), 0.1, inplace=True)
        base = F.interpolate(frame, scale_factor=4, mode="bilinear", align_corners=False)
        return self.conv_last(features) + base

    def _reconstruct_frame(self, frame: torch.Tensor, forward: torch.Tensor, backward: torch.Tensor) -> torch.Tensor:
        height, width = frame.shape[-2:]
        rows = self.reconstruction_rows
        if not rows or height <= rows:
            return self._reconstruct(frame, forward, backward)
        # All layers after fusion have local receptive fields. Three input rows
        # cover the convolutions and bilinear sampling on either side of a strip.
        output = frame.new_empty((1, 3, height * 4, width * 4))
        for begin in range(0, height, rows):
            end = min(begin + rows, height)
            top, bottom = max(0, begin - 3), min(end + 3, height)
            pred = self._reconstruct(frame[..., top:bottom, :], forward[..., top:bottom, :],
                                     backward[..., top:bottom, :])
            output[..., begin * 4:end * 4, :] = pred[..., (begin - top) * 4:(end - top) * 4, :]
        return output

    def predict(self, frames: torch.Tensor, keep: range):
        _, _, height, width = frames.shape
        offload = frames.is_cuda and height * width > 600_000
        forward_flows = [None]
        backward_flows = []
        for index in range(len(frames) - 1):
            earlier, later = frames[index:index + 1], frames[index + 1:index + 2]
            if offload:
                backward_flows.append(self.spynet(earlier, later))
                forward_flows.append(self.spynet(later, earlier))
            else:
                aligned = self.spynet(torch.cat((earlier, later)), torch.cat((later, earlier)))
                backward_flows.append(aligned[:1])
                forward_flows.append(aligned[1:])

        features = frames.new_zeros((1, 64, height, width)).contiguous(memory_format=torch.channels_last)
        backward_features = {}
        for index in range(len(frames) - 1, keep.start - 1, -1):
            if index < len(frames) - 1:
                features = _warp(features, backward_flows[index])
            merged = torch.cat((frames[index:index + 1], features), dim=1)
            features = self.backward_resblocks(merged.contiguous(memory_format=torch.channels_last))
            if index in keep:
                backward_features[index] = features.cpu() if offload else features

        features = torch.zeros_like(features)
        for index in range(keep.stop):
            frame = frames[index:index + 1]
            if index:
                features = _warp(features, forward_flows[index])
            merged = torch.cat((frame, features), dim=1)
            features = self.forward_resblocks(merged.contiguous(memory_format=torch.channels_last))
            if index in keep:
                backward = backward_features.pop(index).to(device=frame.device)
                yield self._reconstruct_frame(frame, features, backward)


class _RealBasicVSR(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.image_cleaning = nn.Sequential(_ResidualStack(3), _conv(64, 3))
        self.basicvsr = _BasicVSR()

    def predict(self, frames: torch.Tensor, keep: range):
        for _ in range(3):
            # Size the working set per frame rather than per sequence.
            residuals = torch.cat([self.image_cleaning(frame) for frame in frames.split(1)])
            frames = frames + residuals
            if residuals.abs().mean().item() < 5 / 255:
                break
        yield from self.basicvsr.predict(frames, keep)


class VideoRestorer:
    scale = 4

    def __init__(self, weights: Path, device: str, fp32: bool, tile: int, tile_pad: int) -> None:
        self.device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )
        self.tile = tile
        self.tile_pad = tile_pad
        self.dtype = torch.float16 if self.device.type == "cuda" and not fp32 else torch.float32
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        self.weights = {
            key.removeprefix("generator_ema."): weight
            for key, weight in checkpoint["state_dict"].items()
            if key.startswith("generator_ema.")
        }
        self.model = self._create_model()

    def _create_model(self) -> _RealBasicVSR:
        model = _RealBasicVSR().eval()
        model.load_state_dict(self.weights, strict=True)
        model.to(device=self.device, dtype=self.dtype, memory_format=torch.channels_last)
        model.basicvsr.spynet.float()
        return model

    def _infer(self, frames: list[np.ndarray], keep: range) -> list[torch.Tensor]:
        sample = np.stack(frames)
        clip = torch.from_numpy(sample).to(device=self.device, dtype=self.dtype).permute(0, 3, 1, 2) / 255
        return [prediction.cpu() for prediction in self.model.predict(clip, keep)]

    def _predict(self, frames: list[np.ndarray], keep: range, tile: int) -> list[torch.Tensor]:
        height, width = frames[0].shape[:2]
        if not tile or max(height, width) <= tile:
            return self._infer(frames, keep)

        scale = self.scale
        overlap = min(self.tile_pad, tile // 4)
        stride = tile - overlap
        outputs = [torch.zeros((1, 3, height * scale, width * scale), dtype=self.dtype) for _ in keep]
        ramp = torch.linspace(0, 1, overlap * scale + 2, dtype=self.dtype)[1:-1]

        def axis_weights(start: int, end: int, length: int) -> torch.Tensor:
            weight = torch.ones((end - start) * scale, dtype=self.dtype)
            if overlap and start > 0:
                weight[:len(ramp)] = ramp
            if overlap and end < length:
                weight[-len(ramp):] = ramp.flip(0)
            return weight

        for top in range(0, max(1, height - overlap), stride):
            bottom = min(top + tile, height)
            py0, py1 = max(top - self.tile_pad, 0), min(bottom + self.tile_pad, height)
            yweight = axis_weights(top, bottom, height)
            for left in range(0, max(1, width - overlap), stride):
                right = min(left + tile, width)
                px0, px1 = max(left - self.tile_pad, 0), min(right + self.tile_pad, width)
                tile_frames = [frame[py0:py1, px0:px1] for frame in frames]
                tile_results = self._infer(tile_frames, keep)
                weight = yweight[:, None] * axis_weights(left, right, width)
                for output, pred in zip(outputs, tile_results):
                    core = pred[
                        ..., (top - py0) * scale:(bottom - py0) * scale, (left - px0) * scale:(right - px0) * scale
                    ]
                    output[..., top * scale:bottom * scale, left * scale:right * scale].add_(core * weight)
        return outputs

    @torch.inference_mode()
    def restore(self, frames: list[np.ndarray], keep: range) -> list[torch.Tensor]:
        height, width = frames[0].shape[:2]
        tile = self.tile or (448 if height * width > 1_650_000 else 0)
        while True:
            try:
                results = self._predict(frames, keep, tile)
            except torch.cuda.OutOfMemoryError:
                if self.device.type != "cuda" or (tile and tile <= 128):
                    raise
            else:
                if all(torch.isfinite(frame).all().item() for frame in results):
                    return [frame.clamp_(0, 1) for frame in results]
                if self.dtype == torch.float32:
                    raise RuntimeError("RealBasicVSR returned nonfinite output")
                self.dtype = torch.float32
                del self.model, results
                torch.cuda.empty_cache()
                self.model = self._create_model()
                print("RealBasicVSR switched to FP32 after a precision error.", flush=True)
                continue
            tile = max(128, tile // 2) if tile else 448
            self.tile = tile
            torch.cuda.empty_cache()
            print(f"RealBasicVSR retrying with {tile}-pixel tiles.", flush=True)
