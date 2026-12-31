# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Serialize one delegated partition. Build paths never cross the runtime boundary."""

import hashlib
import json
import operator
from pathlib import Path

import torch
from executorch.exir._serialize._named_data_store import NamedDataStore
from executorch.exir.backend.backend_details import (
    BackendDetails,
    DelegateScratchSpec,
    PreprocessResult,
)
from torch.utils._pytree import tree_leaves

from . import compiler
from ._metadata import Metadata, Port
from .hef import Hef, _port_spec, _ports
from .operator_support import _boundary, _shape, _target


def _pack(specs, hef, inputs, outputs, page_size):
    if not hef:
        raise ValueError("Empty HEF")
    meta = Metadata(hashlib.sha256(hef).digest(), inputs[0].shape[0], inputs, outputs, page_size)
    store = NamedDataStore()
    store.add_named_data(meta.key, hef, alignment=4096)
    # The SDK retains compile specs in the PTE. Drop the build request and its paths.
    specs.clear()
    return PreprocessResult(
        processed_bytes=meta.encode(),
        data_store_output=store.get_named_data_store_output(),
        scratch_specs=[
            DelegateScratchSpec(p.scratch(page_size), p.name or p.layout)
            for p in inputs + outputs
            if p.layout != "count"
        ],
    )


def _check_ports(kind, nodes, ports):
    for i, (node, port) in enumerate(zip(nodes, ports, strict=True)):
        shape = _boundary(node.meta["val"], getattr(torch, port.dtype))
        if shape != port.shape:
            raise ValueError(f"Invalid HEF {kind} {i} shape. Expected {port.shape}, got {shape}")


def _bind_ports(marker, inputs, results, ports, outputs):
    # EXIR orders the delegate arguments by the subgraph boundary. The marker
    # can consume them in another order, even when all tensor shapes match.
    args, declaration = marker.args
    if len(args) != len(ports) or len(inputs) != len(ports) or set(args) != set(inputs):
        raise ValueError("Expected each HEF input exactly once")
    by_input = dict(zip(args, ports, strict=True))
    bound = tuple(by_input[n] for n in inputs)
    indices = []
    for node in results:
        if node.target is not operator.getitem or node.args[0] is not marker:
            raise ValueError("Expected a projection of the HEF outputs")
        indices.append(node.args[1])
    if any(type(i) is not int for i in indices) or sorted(indices) != list(range(len(outputs))):
        raise ValueError("Invalid HEF output count or duplicate output index")
    if outputs[0].layout == "nms" and indices != [0, 1]:
        raise ValueError("NMS projections must select detections before the count")
    ordered = tuple(outputs[i] for i in indices)
    _check_ports("input", inputs, bound)
    _check_ports("output", results, ordered)
    if declaration != _port_spec(ports, outputs):
        raise ValueError("HEF ports differ from export_hef()")
    return bound, ordered


class HailoDelegate(BackendDetails):
    @staticmethod
    def preprocess(edge_program, compile_specs):
        if len(compile_specs) != 1:
            raise ValueError("Expected one Hailo build request")
        spec = compile_specs[0]
        request = json.loads(spec.value)
        page = request["page_size"]
        layout = request["input_layout"]
        raw = request["quantized"]
        module = edge_program.module()
        inputs = [n for n in module.graph.nodes if n.op == "placeholder"]
        results = tree_leaves(module.graph.output_node().args[0])
        if spec.key == "hef":
            network = Hef._from_description(Path(request["path"]), request)
            batch = inputs[0].meta["val"].shape[0]
            ports, outputs = _ports(network, batch, layout, raw)
            marker = next(
                (n for n in module.graph.nodes if str(_target(n)) == "et_hailo.binary.default"),
                None,
            )
            if marker is None:
                raise ValueError("Expected an export_hef() marker")
            ports, outputs = _bind_ports(marker, inputs, results, ports, outputs)
            return _pack(compile_specs, network.path.read_bytes(), ports, outputs, page)
        if spec.key != "compile":
            raise ValueError(f"Unknown build request {spec.key}")
        if len(inputs) != 1 or len(shape := _shape(inputs[0].meta["val"])) != 4:
            raise ValueError("Expected a single NCHW image")
        shapes = [_shape(n.meta["val"]) for n in results]
        hef, layers = compiler.compile_graph(module, request, shape)
        outputs = tuple(
            Port("nc" if len(dims) == 2 else "nchw", dims, name)
            for name, dims in zip(layers, shapes, strict=True)
        )
        return _pack(compile_specs, hef, (Port("nchw", shape),), outputs, page)
