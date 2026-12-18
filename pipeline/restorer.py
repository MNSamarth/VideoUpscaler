"""Spandrel-based tiled FP16 restoration engine."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import spandrel
import torch
import torch.nn.functional as F


class TiledRestorer:
    """Loads a Spandrel image restoration model and runs memory-safe tiled inference."""

    def __init__(
        self,
        model_path: str | Path,
        device: str = "auto",
        fp16: bool = True,
        tile_size: int = 384,
        tile_pad: int = 16,
        *,
        weak_denoise_path: str | Path | None = None,
        denoise_strength: float = 1.0,
    ) -> None:
        self.model_path = Path(model_path)
        self.weak_denoise_path = Path(weak_denoise_path) if weak_denoise_path is not None else None
        self.denoise_strength = denoise_strength
        if not 0 <= denoise_strength <= 1 or (self.weak_denoise_path is None and denoise_strength != 1):
            raise ValueError("Denoise strength must be in [0, 1] and requires paired weights when below 1")

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.tile_size = tile_size
        self.tile_pad = tile_pad

        descriptor = self._load_descriptor()
        self.descriptor = descriptor
        self.scale = descriptor.scale
        self.size_requirements = descriptor.size_requirements
        self.use_fp16 = bool(fp16 and self.device.type == "cuda" and descriptor.supports_half)
        self.dtype = torch.float16 if self.use_fp16 else torch.float32
        self.model = self._prepare_model(descriptor.model)

    def _load_descriptor(self) -> spandrel.ImageModelDescriptor:
        loader = spandrel.ModelLoader(device="cpu")
        if self.weak_denoise_path is None or self.denoise_strength == 1:
            descriptor = loader.load_from_file(self.model_path)
        elif self.denoise_strength == 0:
            descriptor = loader.load_from_file(self.weak_denoise_path)
        else:
            strong = loader.load_state_dict_from_file(self.model_path)
            weak = loader.load_state_dict_from_file(self.weak_denoise_path)
            if strong.keys() != weak.keys() or any(weak[key].shape != value.shape for key, value in strong.items()):
                raise ValueError("Denoise checkpoints must have matching layers")
            weights = {key: torch.lerp(weak[key], value, self.denoise_strength) for key, value in strong.items()}
            descriptor = loader.load_from_state_dict(weights)
        if not isinstance(descriptor, spandrel.ImageModelDescriptor):
            raise ValueError(f"{self.model_path.name} is not an RGB image restoration model")
        if descriptor.input_channels != 3 or descriptor.output_channels != 3:
            raise ValueError(f"{self.model_path.name} does not accept and return RGB frames")
        return descriptor

    def _prepare_model(self, model: torch.nn.Module) -> torch.nn.Module:
        memory_format = torch.channels_last if self.device.type == "cuda" else torch.contiguous_format
        return model.eval().to(device=self.device, dtype=self.dtype, memory_format=memory_format)

    def _pad_for_size_requirements(self, tile: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """Pad right/bottom edges if the model requires minimum or multiple-of dimensions."""
        _, _, h, w = tile.shape
        req = self.size_requirements
        target_h, target_w = h, w

        if req.minimum:
            target_h = max(target_h, req.minimum)
            target_w = max(target_w, req.minimum)
        if req.multiple_of and req.multiple_of > 1:
            m = req.multiple_of
            target_h = math.ceil(target_h / m) * m
            target_w = math.ceil(target_w / m) * m
        if req.square:
            side = max(target_h, target_w)
            target_h, target_w = side, side

        pad_h = target_h - h
        pad_w = target_w - w
        if pad_h > 0 or pad_w > 0:
            mode = "reflect" if h > pad_h and w > pad_w else "replicate"
            tile = F.pad(tile, (0, pad_w, 0, pad_h), mode=mode)
        return tile, h, w

    @torch.inference_mode()
    def restore_frame(self, frame_rgb_u8: np.ndarray) -> torch.Tensor:
        """
        Upscale a single HxWx3 uint8 RGB frame.

        Automatically falls back from FP16 to FP32 if the model overflows to NaN/Inf.
        Returns a GPU/device float32 tensor of shape (1, 3, H*scale, W*scale) in [0.0, 1.0].
        """
        out = self._restore_with_tile_retry(frame_rgb_u8)
        if not torch.isfinite(out).all().item():
            if not self.use_fp16:
                raise RuntimeError(f"{self.model_path.name} returned invalid values in FP32")
            print(
                f"\n[TiledRestorer] FP16 overflow detected for {self.model_path.name}; "
                "falling back to FP32 for numerical stability.",
                flush=True,
            )
            del out
            self.use_fp16 = False
            self.dtype = torch.float32
            # Reload the checkpoint. Casting half weights up cannot recover their precision.
            del self.model
            del self.descriptor
            torch.cuda.empty_cache()
            self.descriptor = self._load_descriptor()
            self.model = self._prepare_model(self.descriptor.model)
            out = self._restore_with_tile_retry(frame_rgb_u8)
            if not torch.isfinite(out).all().item():
                raise RuntimeError(f"{self.model_path.name} returned invalid values in FP32")
        return out.clamp_(0.0, 1.0)

    def _restore_with_tile_retry(self, frame: np.ndarray) -> torch.Tensor:
        while True:
            try:
                return self._restore_frame_impl(frame)
            except torch.cuda.OutOfMemoryError:
                short_side = min(frame.shape[:2])
                current_tile = min(self.tile_size or short_side, short_side)
                if self.device.type != "cuda" or current_tile <= 64:
                    raise
            # The exception has unwound and released temporary tensors.
            self.tile_size = max(64, current_tile // 2)
            torch.cuda.empty_cache()
            print(f"CUDA memory limit reached. Retrying with {self.tile_size}px tiles.", flush=True)

    def _restore_frame_impl(self, frame_rgb_u8: np.ndarray) -> torch.Tensor:
        h, w, c = frame_rgb_u8.shape
        if c != 3:
            raise ValueError(f"Expected 3-channel RGB frame, got shape {frame_rgb_u8.shape}")

        # Convert HWC uint8 -> NCHW [0, 1] on target device.
        img = (
            torch.from_numpy(frame_rgb_u8)
            .to(device=self.device, dtype=self.dtype)
            .permute(2, 0, 1)
            .unsqueeze(0)
            / 255.0
        )

        scale = self.scale
        out_h, out_w = h * scale, w * scale
        output = torch.empty((1, 3, out_h, out_w), dtype=self.dtype, device=self.device)

        if self.tile_size <= 0 or (w <= self.tile_size and h <= self.tile_size):
            padded, orig_h, orig_w = self._pad_for_size_requirements(img)
            pred = self.model(padded)
            output.copy_(pred[:, :, : orig_h * scale, : orig_w * scale])
            return output.float()

        tiles_x = math.ceil(w / self.tile_size)
        tiles_y = math.ceil(h / self.tile_size)

        for y_idx in range(tiles_y):
            for x_idx in range(tiles_x):
                ofs_x = x_idx * self.tile_size
                ofs_y = y_idx * self.tile_size

                input_end_x = min(ofs_x + self.tile_size, w)
                input_end_y = min(ofs_y + self.tile_size, h)

                padded_start_x = max(ofs_x - self.tile_pad, 0)
                padded_end_x = min(input_end_x + self.tile_pad, w)
                padded_start_y = max(ofs_y - self.tile_pad, 0)
                padded_end_y = min(input_end_y + self.tile_pad, h)

                input_tile = img[
                    :, :, padded_start_y:padded_end_y, padded_start_x:padded_end_x
                ]
                model_tile, tile_h, tile_w = self._pad_for_size_requirements(input_tile)
                output_tile = self.model(model_tile)[:, :, : tile_h * scale, : tile_w * scale]

                out_crop_x0 = (ofs_x - padded_start_x) * scale
                out_crop_x1 = out_crop_x0 + (input_end_x - ofs_x) * scale
                out_crop_y0 = (ofs_y - padded_start_y) * scale
                out_crop_y1 = out_crop_y0 + (input_end_y - ofs_y) * scale

                output[
                    :,
                    :,
                    ofs_y * scale : input_end_y * scale,
                    ofs_x * scale : input_end_x * scale,
                ] = output_tile[:, :, out_crop_y0:out_crop_y1, out_crop_x0:out_crop_x1]

        return output.float()
