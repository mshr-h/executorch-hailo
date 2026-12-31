# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Public lowering facade for precompiled networks and PyTorch models."""

import json
from pathlib import Path

import torch
from executorch.exir import ExecutorchBackendConfig, to_edge_transform_and_lower
from executorch.exir.passes.memory_planning_pass import MemoryPlanningPass

from ._artifacts import finish_manifest
from ._metadata import MAX_BATCH_SIZE, Port
from .backend import HailoDelegate
from .compiler import Build
from .hef import FcrHef, Hef, Nms, Stream, _port_spec, _ports
from .operator_support import HailoOperatorSupport
from .partitioner import HailoPartitioner, dry_run
from .serialization import inspect_pte, rebatch

__all__ = [
    "MAX_BATCH_SIZE",
    "Build",
    "FcrHef",
    "Hef",
    "Nms",
    "Stream",
    "HailoDelegate",
    "HailoOperatorSupport",
    "HailoPartitioner",
    "dry_run",
    "export_hef",
    "from_hef",
    "inspect_pte",
    "lower",
    "rebatch",
]


@torch.library.custom_op("et_hailo::binary", mutates_args=())
def _binary(inputs: list[torch.Tensor], ports: str) -> list[torch.Tensor]:
    raise RuntimeError("A precompiled HEF can only run in the Hailo delegate")


@_binary.register_fake
def _binary_fake(inputs, ports):
    outputs = (Port(**p) for p in json.loads(ports)["outputs"])
    return [inputs[0].new_empty(p.shape, dtype=getattr(torch, p.dtype)) for p in outputs]


def lower(
    program: torch.export.ExportedProgram,
    source: Build | Hef | FcrHef,
    *,
    min_partition_ops=None,
    fallback=None,
    max_transfer_bytes=None,
    page_size=65536,
    input_layout="nchw",
    quantized=False,
):
    """Require a whole graph by default. Select partial delegation explicitly."""
    if fallback not in (None, "xnnpack", "portable"):
        raise ValueError("Expected fallback='xnnpack' or 'portable'")
    if not fallback and (min_partition_ops is not None or max_transfer_bytes is not None):
        raise ValueError("Specify fallback to enable partial delegation")
    if fallback and min_partition_ops is None:
        min_partition_ops = 1
    hailo = HailoPartitioner(
        source,
        min_partition_ops=min_partition_ops,
        max_transfer_bytes=max_transfer_bytes,
        page_size=page_size,
        input_layout=input_layout,
        quantized=quantized,
    )
    backends = [hailo]
    if fallback == "xnnpack":
        from executorch.backends.xnnpack import XnnpackPartitioner

        backends.append(XnnpackPartitioner())
    edge = to_edge_transform_and_lower(
        program,
        transform_passes=[hailo.calibration_pass] if fallback else None,
        partitioner=backends,
    )
    result = edge.to_executorch(
        config=ExecutorchBackendConfig(
            memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False)
        )
    )
    if isinstance(source, Build):
        finish_manifest(Path(source.directory).resolve(), result, hailo.directories)
    return result


def export_hef(
    network: Hef | FcrHef, batch_size: int = 1, *, input_layout="nchw", quantized=False
) -> torch.export.ExportedProgram:
    """Make a HEF call for composition with other methods before lowering."""
    inputs, outputs = _ports(network, batch_size, input_layout, quantized)
    spec = _port_spec(inputs, outputs)

    class Call(torch.nn.Module):
        def forward(self, *args):
            return tuple(_binary(list(args), spec))

    args = tuple(torch.empty(p.shape, dtype=getattr(torch, p.dtype)) for p in inputs)
    return torch.export.export(Call(), args)


def from_hef(
    network: Hef | FcrHef,
    *,
    batch_size: int = 1,
    page_size=65536,
    input_layout="nchw",
    quantized=False,
):
    """Create a single-call, fixed-batch PTE without recompiling the HEF."""
    graph = export_hef(network, batch_size, input_layout=input_layout, quantized=quantized)
    return lower(
        graph, network, page_size=page_size, input_layout=input_layout, quantized=quantized
    )
