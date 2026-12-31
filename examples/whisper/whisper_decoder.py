# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Build the ExecuTorch CPU method, with immutable decoder parameters in the PTE."""

from pathlib import Path

import numpy as np
import torch

from .whisper import MAX_TOKENS


def quantize_rows(weight):
    """Symmetric int8 per output. Use the same rounding for activation rows in C++."""
    scale = np.maximum(np.abs(weight).max(axis=1), 1e-10) / np.float32(127)
    return np.rint(weight / scale[:, None]).astype(np.int8), scale


def decoder_weights(checkpoint, d):
    """Serialize the projection matrices and affine vectors in decoder execution order."""
    try:
        from safetensors import SafetensorError, safe_open
    except ImportError as error:
        raise RuntimeError("Install safetensors with uv for the Whisper pack command") from error

    if d not in (384, 512):
        raise ValueError("Invalid Whisper hidden size")
    matrices, vectors = [], []
    try:
        with safe_open(Path(checkpoint), framework="numpy") as src:

            def read(key, shape):
                t = src.get_tensor("model.decoder." + key)
                if t.shape != shape or t.dtype != np.float32 or not np.isfinite(t).all():
                    raise ValueError(f"Invalid decoder parameter {key}")
                return t

            embeddings = read("embed_tokens.weight", (51865, d))
            positions = read("embed_positions.weight", (448, d))

            def norm(name):
                vectors.extend((read(name + ".weight", (d,)), read(name + ".bias", (d,))))

            def matrix(name, rows=d, cols=d, bias=True):
                values, scales = quantize_rows(read(name + ".weight", (rows, cols)))
                matrices.append(values.ravel())
                vectors.append(scales)
                if bias:
                    vectors.append(read(name + ".bias", (rows,)))

            for layer in range(6 if d == 512 else 4):
                root = f"layers.{layer}."
                for attention in ("self_attn", "encoder_attn"):
                    name = root + attention
                    norm(name + "_layer_norm")
                    matrix(name + ".q_proj")
                    matrix(name + ".k_proj", bias=False)
                    matrix(name + ".v_proj")
                    matrix(name + ".out_proj")
                norm(root + "final_layer_norm")
                matrix(root + "fc1", rows=4 * d)
                matrix(root + "fc2", cols=4 * d)
            norm("layer_norm")
            values, scales = quantize_rows(embeddings)
            matrices.append(values.ravel())
            vectors.append(scales)
    except SafetensorError as error:
        raise ValueError(f"Invalid Whisper checkpoint: {error}") from error
    return (
        torch.from_numpy(embeddings),
        torch.from_numpy(positions),
        torch.from_numpy(np.concatenate(matrices)),
        torch.from_numpy(np.concatenate(vectors)),
    )


# The CPU kernel consumes one complete acoustic window. Keep its dynamic loop
# and per-invocation KV cache inside the operator, with a fixed output ABI.
_lib = torch.library.Library("et_hailo", "FRAGMENT")
_args = "Tensor audio, Tensor control, Tensor embeddings, Tensor positions, Tensor matrices, Tensor vectors"
_lib.define(f"whisper_decode({_args}) -> Tensor")
_lib.define(f"whisper_decode.out({_args}, *, Tensor(a!) out) -> Tensor(a!)")


@torch.library.register_fake("et_hailo::whisper_decode")
def _fake_decode(audio, control, embeddings, positions, matrices, vectors):
    # count, stop reason, steps, then up to 448 - 4 text IDs
    return control.new_empty((MAX_TOKENS + 3,))


class Decoder(torch.nn.Module):
    def __init__(self, checkpoint, width):
        super().__init__()
        names = ("embeddings", "positions", "matrices", "vectors")
        for name, tensor in zip(names, decoder_weights(checkpoint, width), strict=True):
            self.register_buffer(name, tensor)

    def forward(self, audio, control):
        return torch.ops.et_hailo.whisper_decode.default(
            audio, control, self.embeddings, self.positions, self.matrices, self.vectors
        )
