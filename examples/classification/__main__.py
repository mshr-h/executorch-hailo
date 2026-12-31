# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Classify a batch of images with one of the supported input conventions."""

import argparse
from pathlib import Path

import torch

from executorch_hailo import register

from . import PRESETS, preprocess


def _labels(path):
    # Match std::getline even when a label contains a Unicode line separator.
    with path.open(encoding="utf-8", newline="\n") as source:
        return [line.removesuffix("\n").removesuffix("\r") for line in source]


def _rank(outputs, batch):
    if len(outputs) != 1:
        raise ValueError("Expected a single classifier output")
    scores = outputs[0]
    if (
        not isinstance(scores, torch.Tensor)
        or scores.dtype != torch.float32
        or scores.ndim != 2
        or scores.size(0) != batch
        or scores.size(1) == 0
        or not torch.isfinite(scores).all()
    ):
        raise ValueError("Expected finite float32 [batch, classes] logits")
    # Softmax can round distinct scores to zero. Break exact ties by class ID.
    indices = scores.argsort(dim=1, descending=True, stable=True)[:, :5]
    return indices.tolist(), scores.double().softmax(dim=1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--preprocess", required=True, choices=PRESETS)
    cli.add_argument("--image", type=Path, required=True, action="append")
    cli.add_argument("--labels", type=Path)
    args = cli.parse_args()
    try:
        program = register().load_program(args.model)
        meta = program.metadata("forward")
        expected = (len(args.image), 3, 224, 224)
        if meta.num_inputs() != 1 or meta.num_outputs() != 1:
            cli.error("Expected a classifier with one input and one output")
        info = meta.input_tensor_meta(0)
        if (
            info.dtype_name() != "float32"
            or tuple(info.sizes()) != expected
            or len(args.image) > 63
        ):
            cli.error("Expected one float32 RGB image per 224x224 batch entry (1–63 images)")
        batch = torch.stack([preprocess(p, args.preprocess) for p in args.image])
        outputs = program.load_method("forward").execute([batch])
        ranking, probabilities = _rank(outputs, len(batch))
        labels = _labels(args.labels) if args.labels else None
        if labels is not None and len(labels) != probabilities.size(1):
            cli.error("Expected one label per class")
        for i, indices in enumerate(ranking):
            if len(batch) > 1:
                print(f"image={i}")
            for index in indices:
                name = " " + labels[index] if labels else ""
                print(f"{index} {probabilities[i, index].item():.6g}{name}")
    except (OSError, ValueError, RuntimeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
