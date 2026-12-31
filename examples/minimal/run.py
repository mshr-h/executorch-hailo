# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Run one preprocessed float32 tensor through a standalone PTE."""

import argparse
from pathlib import Path

import numpy as np
import torch

from executorch_hailo import register


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("input", type=Path, help="Raw contiguous float32, including the batch")
    args = cli.parse_args()
    program = register().load_program(args.model)
    meta = program.metadata("forward")
    if meta.num_inputs() != 1:
        cli.error("Expected one input")
    info = meta.input_tensor_meta(0)
    if info.dtype_name() != "float32":
        cli.error("This example requires a model with a float32 input")
    shape = info.sizes()
    if args.input.stat().st_size != 4 * int(np.prod(shape)):
        cli.error(f"Expected a complete float32 tensor with shape {shape}")
    x = torch.from_numpy(np.fromfile(args.input, np.float32).reshape(shape))
    for y in program.load_method("forward").execute([x]):
        print("Output shape", *y.shape)


if __name__ == "__main__":
    main()
