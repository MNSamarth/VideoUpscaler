"""A compact 2x luminance network with an export path for GPU playback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


DETAIL_LIMIT = 0.16
NEGATIVE_SLOPE = 0.1


class PlaybackModel(nn.Module):
    """Predict four subpixel corrections to a bilinear 2x reconstruction."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Conv2d(inputs, outputs, 3, padding=1, padding_mode="replicate")
            for inputs, outputs in ((1, 8), (8, 8), (8, 4))
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, luma: torch.Tensor) -> torch.Tensor:
        features = F.leaky_relu(self.layers[0](luma), NEGATIVE_SLOPE)
        features = F.leaky_relu(self.layers[1](features), NEGATIVE_SLOPE)
        correction = F.pixel_shuffle(self.layers[2](features), 2).clamp(-DETAIL_LIMIT, DETAIL_LIMIT)
        base = F.interpolate(luma, scale_factor=2, mode="bilinear", align_corners=False)
        return (base + correction).clamp(0, 1)


def _vec4(values: np.ndarray) -> str:
    coefficients = ", ".join(f"{value:.8e}" for value in values)
    return f"vec4({coefficients})"


def _convolution_passes(model: PlaybackModel) -> list[str]:
    passes = []
    inputs = ["HOOKED"]
    for index, layer in enumerate(model.layers):
        weights = layer.weight.detach().cpu().numpy()
        biases = layer.bias.detach().cpu().numpy()
        outputs = []
        for channel in range(0, layer.out_channels, 4):
            name = f"PLAYBACK_{index}_{channel // 4}"
            outputs.append(name)
            targets = slice(channel, channel + 4)
            lines = [f"//!DESC Playback CNN layer {index + 1} group {channel // 4 + 1}", "//!HOOK LUMA"]
            lines.extend(f"//!BIND {texture}" for texture in inputs)
            lines.extend((f"//!SAVE {name}", "//!COMPONENTS 4", "", "vec4 hook() {",
                          f"    vec4 sum = {_vec4(biases[targets])};"))
            for group, texture in enumerate(inputs):
                for y in range(3):
                    for x in range(3):
                        sample = f"{texture}_texOff(vec2({x - 1}.0, {y - 1}.0))"
                        if layer.in_channels == 1:
                            term = f"{_vec4(weights[targets, 0, y, x])} * {sample}.r"
                        else:
                            columns = ", ".join(_vec4(weights[targets, group * 4 + column, y, x])
                                                for column in range(4))
                            term = f"mat4({columns}) * {sample}"
                        lines.append(f"    sum += {term};")
            activation = "sum" if index == len(model.layers) - 1 else f"max(sum, {NEGATIVE_SLOPE} * sum)"
            lines.extend((f"    return {activation};", "}"))
            passes.append("\n".join(lines))
        inputs = outputs
    return passes


def export_shader(model: PlaybackModel, destination: Path) -> None:
    """Write the trained weights and inference passes in mpv/libplacebo syntax."""
    output = f"""//!DESC Playback CNN subpixel reconstruction
//!HOOK LUMA
//!BIND HOOKED
//!BIND PLAYBACK_2_0
//!WIDTH HOOKED.w 2 *
//!HEIGHT HOOKED.h 2 *
//!OFFSET ALIGN
//!COMPONENTS 1

vec4 hook() {{
    vec2 pixel = HOOKED_pos * HOOKED_size;
    vec2 center = (floor(pixel) + 0.5) * PLAYBACK_2_0_pt;
    ivec2 phase = ivec2(floor(2.0 * fract(pixel)));
    vec4 residual = PLAYBACK_2_0_tex(center);

    // Match the bilinear base used during training, including at the border.
    vec2 shifted = pixel - 0.5;
    vec2 low = floor(shifted) + 0.5;
    vec2 fraction = fract(shifted);
    float top = mix(HOOKED_tex(low * HOOKED_pt).r,
                    HOOKED_tex((low + vec2(1.0, 0.0)) * HOOKED_pt).r, fraction.x);
    float bottom = mix(HOOKED_tex((low + vec2(0.0, 1.0)) * HOOKED_pt).r,
                       HOOKED_tex((low + 1.0) * HOOKED_pt).r, fraction.x);
    float delta = clamp(residual[phase.y * 2 + phase.x], -{DETAIL_LIMIT}, {DETAIL_LIMIT});
    return vec4(clamp(mix(top, bottom, fraction.y) + delta, 0.0, 1.0), 0.0, 0.0, 1.0);
}}
"""
    destination.write_text("\n\n".join([*_convolution_passes(model), output]), encoding="ascii")
