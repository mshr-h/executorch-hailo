# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Plan static Edge regions and assign each its own calibration and build request."""

import json
import math
import operator
from pathlib import Path

from executorch.exir import to_edge_transform_and_lower
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.backend.partitioner import DelegationSpec, Partitioner, PartitionResult
from executorch.exir.backend.utils import tag_constant_data
from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner
from torch.utils._pytree import tree_leaves

from ._calibration import CalibrationPass, calibrations
from ._metadata import check_page
from .backend import HailoDelegate
from .compiler import Build, probe
from .hef import FcrHef, Hef, check_io
from .operator_support import HailoOperatorSupport, _shape, _target


def _positive(name, value):
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError(f"{name} must be a positive integer")


def _reachable(nodes, activation):
    # Follow the image through CPU operators too. A CPU result computed only
    # from lifted weights must not become the input of a Hailo region.
    reached = {activation}
    for node in nodes:
        if any(parent in reached for parent in node.all_input_nodes):
            reached.add(node)
    return reached


def _candidate(group, activation, reached, minimum, budget):
    # Lifted weights and buffers stay in the region. Activations cross the device boundary.
    members = set(group)
    external = {
        p
        for n in group
        for p in n.all_input_nodes
        if p not in members and (p.op != "placeholder" or p is activation)
    }
    outputs = [n for n in group if any(u not in members for u in n.users)]
    count = sum(
        n.target is not operator.getitem and str(_target(n)) != "aten.view_copy.default"
        for n in group
    )
    entry = {
        "nodes": [n.name for n in group],
        "ops": count,
        "inputs": sorted(n.name for n in external),
        "outputs": [n.name for n in outputs],
        "transfer_bytes": None,
        "reason": None,
    }
    if not count:
        entry["reason"] = "no computation in view-only partition"
    elif len(external) != 1 or not outputs:
        entry["reason"] = "requires one activation input and at least one output"
    elif not external.issubset(reached):
        entry["reason"] = "activation must depend on the model input"
    elif not all(node in reached for node in outputs):
        entry["reason"] = "all outputs must depend on the activation input"
    else:
        try:
            inp = next(iter(external))
            dims = _shape(inp.meta["val"])
            if len(dims) != 4:
                raise ValueError("requires an NCHW input")
            sizes = [math.prod(dims), *(math.prod(_shape(n.meta["val"])) for n in outputs)]
            entry["transfer_bytes"] = 4 * sum(sizes)
        except ValueError as error:
            entry["reason"] = str(error)
        else:
            if count < minimum:
                entry["reason"] = "below min_partition_ops"
            elif budget is not None and entry["transfer_bytes"] > budget:
                entry["reason"] = "above max_transfer_bytes"
    return entry, external


def _plan(ep, minimum, budget):
    activation = _signature(ep, 1, image=True)
    support = HailoOperatorSupport()
    nodes = [n for n in ep.graph.nodes if n.op == "call_function"]
    reached = _reachable(nodes, activation)
    reasons = {n: support.reason(n) for n in nodes}
    parts = CapabilityBasedPartitioner(
        ep.graph_module, support, allows_single_node_partition=True, skip_horizontal_fusion=True
    ).propose_partitions()
    order = {node: i for i, node in enumerate(nodes)}
    groups = [sorted(p.nodes, key=order.__getitem__) for p in parts]
    groups.sort(key=lambda group: order[group[0]])
    selected = []
    candidates = []
    tags = {}
    for group in groups:
        entry, inputs = _candidate(group, activation, reached, minimum, budget)
        if entry["reason"] is None:
            tag = f"hailo_{len(selected)}"
            selected.append((tag, group, next(iter(inputs))))
            entry["tag"] = tag
            tags.update(dict.fromkeys(group, tag))
        else:
            for n in group:
                reasons[n] = reasons[n] or entry["reason"]
        candidates.append(entry)
    return selected, {
        "partitions": candidates,
        "selected": len(selected),
        "nodes": [
            {"name": n.name, "op": str(_target(n)), "partition": tags.get(n), "reason": reasons[n]}
            for n in nodes
        ],
    }


def _signature(ep, count, *, image):
    sig = ep.graph_signature
    if sig.buffers_to_mutate or sig.user_inputs_to_mutate or len(sig.user_inputs) != count:
        raise ValueError(f"Hailo requires a pure graph with {count} inputs")
    if image:
        (name,) = sig.user_inputs
        activation = next((n for n in ep.graph.nodes if n.name == name), None)
        if activation is None or len(_shape(activation.meta.get("val"))) != 4:
            raise ValueError("Expected an NCHW image")
        return activation


def dry_run(program, *, min_partition_ops=1, max_transfer_bytes=None):
    """Inspect supported Edge regions without probing an adapter or accessing calibration."""
    if min_partition_ops is None:
        raise ValueError("min_partition_ops must be a positive integer")
    _positive("min_partition_ops", min_partition_ops)
    _positive("max_transfer_bytes", max_transfer_bytes)
    edge = to_edge_transform_and_lower(program).exported_program()
    return _plan(edge, min_partition_ops, max_transfer_bytes)[1]


class HailoPartitioner(Partitioner):
    """Strict whole-graph export unless an explicit minimum region size is set."""

    def __init__(
        self,
        source: Build | Hef | FcrHef,
        *,
        min_partition_ops=None,
        max_transfer_bytes=None,
        page_size=65536,
        input_layout="nchw",
        quantized=False,
    ):
        super().__init__()
        _positive("min_partition_ops", min_partition_ops)
        _positive("max_transfer_bytes", max_transfer_bytes)
        if max_transfer_bytes is not None and min_partition_ops is None:
            raise ValueError("max_transfer_bytes requires partial delegation")
        if min_partition_ops is not None and not isinstance(source, Build):
            raise ValueError("Partial delegation requires a compiler Build")
        self.source = source
        self.minimum = min_partition_ops
        self.budget = max_transfer_bytes
        self.page_size = check_page(page_size)
        self.input_layout = check_io(source, input_layout, quantized)
        self.quantized = quantized
        self.directories = []
        self.calibration_pass = CalibrationPass()

    def transform_for_pre_decomposition(self, exported_program):
        # A direct to_edge_transform_and_lower call without custom passes can
        # reuse the original weights if their identity is verified at partition.
        if self.minimum is not None:
            self.calibration_pass.call(exported_program)
        return exported_program

    def _partial(self, ep, weights):
        selected, report = _plan(ep, self.minimum, self.budget)
        root = Path(self.source.directory).resolve()
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f"Use an empty compilation directory: {root}")
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        (root / "plan.json").write_text(json.dumps(report, indent=2) + "\n")
        if not selected:
            return {}
        request = self.source.request()
        request["probe"] = probe(request)
        paths = calibrations(ep, weights, [p for _, _, p in selected], root, request)
        tags = {}
        for tag, group, inp in selected:
            for node in group:
                node.meta["delegation_tag"] = tag
            self.directories.append(root / tag)
            tags[tag] = self._delegation(
                "compile",
                dict(request, directory=str(root / tag), calibration=str(paths[inp.name])),
            )
        return tags

    def _delegation(self, kind, request):
        spec = CompileSpec(
            kind,
            json.dumps(
                dict(
                    request,
                    page_size=self.page_size,
                    input_layout=self.input_layout,
                    quantized=self.quantized,
                )
            ).encode(),
        )
        return DelegationSpec(HailoDelegate.__name__, [spec])

    def partition(self, exported_program):
        self.directories = []
        weights, self.calibration_pass.weights = self.calibration_pass.weights, {}
        if self.minimum is not None:
            tags = self._partial(exported_program, weights)
            tag_constant_data(exported_program)
            return PartitionResult(exported_program, tags)
        activation = _signature(
            exported_program,
            len(self.source.inputs) if isinstance(self.source, FcrHef) else 1,
            image=isinstance(self.source, Build),
        )
        nodes = [n for n in exported_program.graph.nodes if n.op == "call_function"]
        binary = isinstance(self.source, (Hef, FcrHef))
        if not nodes:
            raise ValueError("No operations to delegate")
        if binary:
            if str(_target(nodes[0])) != "et_hailo.binary.default" or any(
                n.target is not operator.getitem for n in nodes[1:]
            ):
                raise ValueError("Use from_hef() for precompiled networks")
        else:
            support = HailoOperatorSupport()
            unsupported = [
                f"{n.name} ({_target(n)}): {why}" for n in nodes if (why := support.reason(n))
            ]
            if unsupported:
                raise NotImplementedError("Unsupported Hailo operations: " + ", ".join(unsupported))
            outputs = tree_leaves(exported_program.graph.output_node().args[0])
            computed = _reachable(nodes, activation) - {activation}
            unique = set(outputs)
            if not outputs or len(unique) != len(outputs) or not unique.issubset(computed):
                raise ValueError(
                    "Whole-graph delegation requires distinct computed tensor outputs "
                    "that depend on the input"
                )
            for node in outputs:
                _shape(node.meta["val"])
            self.directories.append(Path(self.source.directory).resolve())
        for n in nodes:
            n.meta["delegation_tag"] = "hailo_0"
        tag_constant_data(exported_program)
        return PartitionResult(
            exported_program,
            {"hailo_0": self._delegation("hef" if binary else "compile", self.source.request())},
        )
