# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Offline inspection and rebatching of standalone delegated programs."""

import hashlib
import struct
from pathlib import Path

from ._metadata import TARGET, VERSION, Metadata
from .backend import HailoDelegate
from .hef import FcrHef, Hef, Nms, Stream, _check_batch


def _at(items, index):
    if not 0 <= index < len(items):
        raise ValueError("PTE reference out of bounds")
    return items[index]


def _read_pte(path):
    from executorch.exir._serialize._program import deserialize_pte_binary
    from executorch.exir._serialize.generated.executorch_flatbuffer.Program import Program

    data = Path(path).read_bytes()
    if not Program.ProgramBufferHasIdentifier(data, 0):
        raise ValueError("Invalid or unsupported ExecuTorch PTE identifier")
    try:
        return deserialize_pte_binary(data)
    except (struct.error, IndexError, KeyError, ValueError, OverflowError) as error:
        raise ValueError("Invalid ExecuTorch PTE") from error


def _read_delegate(file, delegate):
    if delegate.compile_specs:
        raise ValueError("Unsupported HailoDelegate format. Repack the HEF with this version")
    data = _at(file.program.backend_delegate_data, delegate.processed.index).data
    meta = Metadata.decode(bytes(data))
    entry = file.named_data.pte_data.get(meta.key) if file.named_data else None
    if not entry:
        raise ValueError("Missing embedded HEF")
    hef = _at(file.named_data.buffers, entry.buffer_index)
    if not hef or hashlib.sha256(hef).digest() != meta.digest:
        raise ValueError("Embedded HEF checksum mismatch")
    return meta, hef


def _check_calls(plan, index, meta):
    from executorch.exir.scalar_type import ScalarType
    from executorch.exir.schema import DelegateCall, Tensor, TensorShapeDynamism

    types = {"int64": ScalarType.LONG, "uint8": ScalarType.BYTE, "float32": ScalarType.FLOAT}
    ports = meta.inputs + meta.outputs
    found = False
    for chain in plan.chains:
        for instruction in chain.instructions:
            call = instruction.instr_args
            if not isinstance(call, DelegateCall) or call.delegate_index != index:
                continue
            found = True
            if len(call.args) != len(ports):
                raise ValueError("PTE argument count does not match delegate metadata")
            for arg, port in zip(call.args, ports, strict=True):
                tensor = _at(plan.values, arg).val
                if (
                    not isinstance(tensor, Tensor)
                    or tensor.scalar_type != types[port.dtype]
                    or tuple(tensor.sizes) != port.shape
                    or tensor.shape_dynamism != TensorShapeDynamism.STATIC
                    or list(tensor.dim_order) != list(range(len(port.shape)))
                ):
                    raise ValueError("PTE tensor does not match delegate metadata")
            if [s.size for s in call.scratch or []] != meta.scratch:
                raise ValueError("PTE scratch sizes do not match delegate metadata")
    if not found:
        raise ValueError("Missing HailoDelegate call")


def inspect_pte(pte_path, *, verbose=False):
    """Verify embedded Hailo metadata and HEFs without loading a device library."""

    def describe(port):
        info = {"layout": port.layout, "shape": port.shape, "dtype": port.dtype}
        if port.classes:
            info["classes"] = port.classes
        if verbose:
            info["name"] = port.name or None
        return info

    file = _read_pte(pte_path)
    results = []
    for plan in file.program.execution_plan:
        for index, delegate in enumerate(plan.delegates):
            if delegate.id != HailoDelegate.__name__:
                continue
            meta, hef = _read_delegate(file, delegate)
            _check_calls(plan, index, meta)
            info = {
                "method": plan.name,
                "delegate_index": index,
                "version": VERSION,
                "page_size": meta.page_size,
                "scratch_bytes": sum(meta.scratch),
                "target": TARGET,
                "batch": meta.batch,
                "inputs": list(map(describe, meta.inputs)),
                "outputs": list(map(describe, meta.outputs)),
                "hef_bytes": len(hef),
            }
            if verbose:
                info["sha256"] = meta.digest.hex()
            results.append(info)
    if not results:
        raise ValueError("No HailoDelegate found")
    return results


def rebatch(pte_path, *, batch_size: int, page_size=None):
    """Repack a standalone HailoDelegate PTE. No HailoRT installation is required."""
    import tempfile

    from executorch.exir.schema import DelegateCall
    from executorch.extension.pytree import from_str

    from .lowering import export_hef, lower

    _check_batch(batch_size)
    file = _read_pte(pte_path)
    if len(file.program.execution_plan) != 1:
        raise ValueError("rebatch requires a single forward method")
    (plan,) = file.program.execution_plan
    if len(plan.delegates) != 1 or len(plan.chains) != 1 or len(plan.chains[0].instructions) != 1:
        raise ValueError("Expected a single HailoDelegate forward call")
    (delegate,) = plan.delegates
    call = plan.chains[0].instructions[0].instr_args
    if (
        plan.name != "forward"
        or plan.operators
        or delegate.id != HailoDelegate.__name__
        or not isinstance(call, DelegateCall)
        or call.delegate_index != 0
    ):
        raise ValueError("Expected a single HailoDelegate forward call")
    meta, hef = _read_delegate(file, delegate)
    _check_calls(plan, 0, meta)
    split = len(meta.inputs)
    if call.args[:split] != plan.inputs:
        raise ValueError("PTE inputs do not match delegate arguments")
    # Edge can return the delegate's values in a different order from the call.
    produced = call.args[split:]
    if len(set(produced)) != len(produced) or sorted(produced) != sorted(plan.outputs):
        raise ValueError("PTE must return each delegate output exactly once")
    if meta.outputs[0].layout == "nms" and produced != plan.outputs:
        raise ValueError("PTE must return NMS detections before the count")
    ports = dict(zip(produced, meta.outputs, strict=True))
    ordered = tuple(ports[index] for index in plan.outputs)

    def shape(port):
        if port.layout == "nhwc":
            return (1, port.shape[3], *port.shape[1:3])
        return (1, *port.shape[1:])

    def streams(ports):
        return tuple(Stream(p.name, shape(p)) for p in ports)

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "network.hef"
        path.write_bytes(hef)
        first, out = meta.inputs[0], ordered[0]
        if first.layout == "fcr":
            network = FcrHef(path, streams(meta.inputs), streams(ordered))
        else:
            outputs = (
                Nms(out.classes, out.shape[1], out.name)
                if out.layout == "nms"
                else streams(ordered)
            )
            network = Hef(path, shape(first), outputs, first.name)
        layout = "nhwc" if first.layout == "nhwc" else "nchw"
        graph = export_hef(network, batch_size, input_layout=layout, quantized=first.quantized)
        # The HEF marker uses flat arguments and tuple results. Keep the original
        # method's container structure when EXIR emits the new execution plan.
        containers = plan.container_meta_type
        signature = graph.module_call_graph[0].signature
        signature.in_spec = (
            from_str(containers.encoded_inp_str) if containers.encoded_inp_str else None
        )
        signature.out_spec = (
            from_str(containers.encoded_out_str) if containers.encoded_out_str else None
        )
        return lower(
            graph,
            network,
            input_layout=layout,
            quantized=first.quantized,
            page_size=meta.page_size if page_size is None else page_size,
        )
