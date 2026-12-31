# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Capture each distinct partition input from the unpartitioned Edge graph."""

from pathlib import Path

import torch
from executorch.exir.pass_base import ExportedProgramPassBase, ExportedProgramPassResult
from torch._subclasses.fake_tensor import maybe_get_fake_mode
from torch.export.graph_signature import InputKind

from .compiler import check_dataset
from .operator_support import _shape


class CalibrationPass(ExportedProgramPassBase):
    """Keep the final Edge weights until ExecuTorch partitions the method with fake tensors."""

    def __init__(self):
        self.weights = {}

    def call(self, exported_program):
        self.weights = dict(exported_program.state_dict)
        return ExportedProgramPassResult(exported_program, False)


def _lifted_args(ep, weights):
    args = []
    for spec in ep.graph_signature.input_specs:
        if spec.kind is InputKind.USER_INPUT:
            args.append(None)
        elif spec.target in ep.constants:
            args.append(ep.constants[spec.target])
        else:
            value = ep.state_dict.get(spec.target)
            if value is None:
                raise ValueError(f"Missing calibration weight {spec.target}")
            mode = maybe_get_fake_mode(value)
            if mode is not None:
                # EXIR creates a memoized fake from each final weight. An Edge pass
                # can replace a parameter without changing its name or shape.
                real = weights.get(spec.target)
                if (
                    real is None
                    or maybe_get_fake_mode(real) is not None
                    or mode.from_tensor(real, static_shapes=True) is not value
                ):
                    raise ValueError(
                        f"Cannot verify calibration weight {spec.target}. "
                        "Run partitioner.calibration_pass as the last Edge transform."
                    )
                value = real
            args.append(value)
    return args


def calibrations(ep, weights, boundaries, root, request):
    import numpy as np

    source = Path(request["calibration"])
    (original,) = ep.graph_signature.user_inputs
    paths = {original: source}
    captures = {n.name: _shape(n.meta["val"]) for n in boundaries if n.name != original}
    if not captures:
        return paths
    args = _lifted_args(ep, weights)
    shape = _shape(next(n.meta["val"] for n in ep.graph.nodes if n.name == original))
    if len(shape) != 4:
        raise ValueError("Expected NCHW calibration input")
    minimum = request["probe"]["capabilities"]["min_calibration_samples"]
    inputs = check_dataset(source, shape, request["validation_samples"], minimum=minimum)
    index = next(i for i, x in enumerate(args) if x is None)
    arrays = {}
    for i, (name, shape) in enumerate(captures.items()):
        paths[name] = root / f"activation_{i}.npy"
        arrays[name] = np.lib.format.open_memmap(
            paths[name], mode="w+", dtype=np.float32, shape=(len(inputs), *shape[1:])
        )

    class Recorder(torch.fx.Interpreter):
        def run_node(self, node):
            value = super().run_node(node)
            if node.name in arrays:
                if _shape(value) != captures[node.name] or not torch.isfinite(value).all():
                    raise ValueError(f"Invalid calibration activation at {node.name}")
                arrays[node.name][self.sample] = value[0].numpy()
            return value

    recorder = Recorder(ep.graph_module)
    with torch.no_grad():
        for i, row in enumerate(inputs):
            args[index] = torch.from_numpy(row[None].copy())
            recorder.sample = i
            recorder.run(*args, enable_io_processing=False)
    for array in arrays.values():
        array.flush()
    return paths
