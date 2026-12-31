# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Export the fixed-window multilingual Whisper encoder to ExecuTorch XNNPACK."""

import torch
from torch import nn
from torch.nn import functional as F

from .whisper import VARIANTS


class _Norm(nn.LayerNorm):
    def forward(self, x):
        # Decompose LayerNorm into XNNPACK reductions and elementwise operations.
        y = x - x.mean(-1, keepdim=True)
        variance = (y * y).mean(-1, keepdim=True)
        return y * torch.rsqrt(variance + self.eps) * self.weight + self.bias


class _Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, x):
        # Batch one, 64 channels per head. Keep both matmuls as explicit BMM.
        frames, width = x.shape

        def heads(t):
            return t.reshape(frames, width // 64, 64).transpose(0, 1)

        q, k, v = (heads(t) for t in self.qkv(x).split([width] * 3, dim=-1))
        weights = torch.bmm(q * 0.125, k.transpose(1, 2)).softmax(-1)
        context = torch.bmm(weights, v).transpose(0, 1).reshape(frames, width)
        return self.out_proj(context)


class _Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.self_attn = _Attention(width)
        self.self_attn_layer_norm = _Norm(width)
        self.fc1 = nn.Linear(width, 4 * width)
        self.fc2 = nn.Linear(4 * width, width)
        self.final_layer_norm = _Norm(width)

    def forward(self, x):
        x = x + self.self_attn(self.self_attn_layer_norm(x))
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class Encoder(nn.Module):
    def __init__(self, width, frames):
        super().__init__()
        self.conv1 = nn.Conv1d(80, width, 3, padding=1)
        self.conv2 = nn.Conv1d(width, width, 3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(frames // 2, width)
        self.layers = nn.Sequential(*[_Block(width) for _ in range(6 if width == 512 else 4)])
        self.layer_norm = _Norm(width)

    def forward(self, mel):
        x = mel.reshape(1, -1, 80).transpose(1, 2)
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = x.squeeze(0).transpose(0, 1) + self.embed_positions.weight
        x = self.layer_norm(self.layers(x))
        return x.reshape(1, 1, *x.shape)


def load_encoder(path, width, frames):
    """Read just the encoder, fusing Q/K/V before quantization and lowering."""
    try:
        from safetensors import SafetensorError, safe_open
    except ImportError as error:
        raise RuntimeError("Install safetensors with uv for the Whisper pack command") from error

    with torch.device("meta"):
        model = Encoder(width, frames)
    weights = {}
    try:
        with safe_open(path, framework="pt", device="cpu") as src:

            def read(key, shape):
                tensor = src.get_tensor("model.encoder." + key)
                if (
                    tensor.shape != shape
                    or tensor.dtype != torch.float32
                    or not torch.isfinite(tensor).all()
                ):
                    raise ValueError(f"Invalid encoder parameter {key}")
                return tensor

            for key, param in model.state_dict().items():
                if ".qkv." in key:
                    # Whisper omits the key bias. Preserve that zero term in
                    # the combined projection and quantize each row separately.
                    shape = (width, *param.shape[1:])
                    weights[key] = torch.cat(
                        [
                            torch.zeros(width, dtype=torch.float32)
                            if c == "k" and key.endswith("bias")
                            else read(key.replace(".qkv.", f".{c}_proj."), shape)
                            for c in "qkv"
                        ]
                    )
                elif key == "embed_positions.weight":
                    weights[key] = read(key, (1500, width))[: frames // 2].clone()
                else:
                    weights[key] = read(key, param.shape)
    except SafetensorError as error:
        raise ValueError(f"Invalid Whisper encoder checkpoint: {error}") from error
    model.load_state_dict(weights, assign=True)
    return model.eval().requires_grad_(False)


def export_cpu_encoder(variant, directory):
    try:
        from executorch.backends.xnnpack import XnnpackPartitioner
    except ImportError as error:
        raise RuntimeError("CPU export needs the full ExecuTorch SDK with XNNPACK") from error
    from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
        XNNPACKQuantizer,
        get_symmetric_quantization_config,
    )
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    seconds, width = VARIANTS[variant]
    frames = seconds * 100
    model = load_encoder(directory / f"{variant}.safetensors", width, frames)
    sample = (torch.zeros(1, 1, frames, 80),)
    quantizer = XNNPACKQuantizer().set_module_type(
        nn.Linear, get_symmetric_quantization_config(is_per_channel=True, is_dynamic=True)
    )
    graph = torch.export.export(model, sample).module()
    prepared = prepare_pt2e(graph, quantizer)
    # Observe only weights. Activation scales are computed at inference time.
    prepared(*sample)
    return torch.export.export(convert_pt2e(prepared), sample), XnnpackPartitioner()
