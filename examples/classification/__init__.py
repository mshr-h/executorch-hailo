# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Shared image preprocessing for calibration, evaluation and inference."""

import numpy as np
import torch
from PIL import Image

PRESETS = {"resnet18": 256, "mobilenet_v2": 232, "rgb255": 256}


def preprocess(path, preset):
    try:
        image = Image.open(path, formats=["JPEG", "PNG"])
    except Image.DecompressionBombError as error:
        raise ValueError("Image exceeds Pillow's total pixel limit") from error
    with image as src:
        w, h = src.size
        if max(w, h) > 16384:
            raise ValueError("Image width and height must not exceed 16384 pixels")
        # stb_image keeps the high byte when converting 16-bit PNG to RGB8.
        if src.mode == "I;16":
            src = Image.fromarray((np.asarray(src) >> 8).astype(np.uint8))
        rgb = np.asarray(src.convert("RGB"))
    # Match the C++ bilinear sampling grid, including the crop origin.
    edge = PRESETS[preset]
    rw, rh = edge * w // min(w, h), edge * h // min(w, h)

    def coordinates(original, resized):
        centers = np.arange(224) + (resized - 224) // 2 + 0.5
        pos = np.clip(centers * original / resized - 0.5, 0, original - 1)
        low = pos.astype(np.intp)
        return low, np.minimum(low + 1, original - 1), (pos - low)[:, None]

    x0, x1, dx = coordinates(w, rw)
    y0, y1, dy = coordinates(h, rh)

    def row(y):
        return (1 - dx) * rgb[y[:, None], x0] + dx * rgb[y[:, None], x1]

    t = ((1 - dy[:, None]) * row(y0) + dy[:, None] * row(y1)).astype(np.float32)
    if preset != "rgb255":
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        sd = np.array([0.229, 0.224, 0.225], np.float32)
        # Match std::round even for the float32 value just below 0.5.
        pixels = np.floor(t.astype(np.float64) + 0.5).astype(np.float32)
        t = (pixels / 255 - mean) / sd
    return torch.from_numpy(t).permute(2, 0, 1).contiguous()
