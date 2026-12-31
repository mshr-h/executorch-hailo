# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Edge to ONNX and out-of-process Hailo compilation. No target SDK is imported here."""

import json
from dataclasses import dataclass
from pathlib import Path

from ._artifacts import compile_or_reuse, digest, versions
from ._protocol import (
    CHECK_TIMEOUT_S,
    PROTOCOL_VERSION,
    CompilerError,
    _adapter_path,
    _timeout,
    check_compiler,
    invoke,
)

__all__ = ["Build", "CompilerError", "check_compiler"]


@dataclass(frozen=True)
class Build:
    calibration: Path
    directory: Path
    compiler: Path | None = None
    timeout_s: float = 1800
    validation_samples: int = 4
    cache_dir: Path | None = None

    def request(self):
        _validation_count(self.validation_samples)
        return {
            "validation_samples": self.validation_samples,
            "cache_dir": str(Path(self.cache_dir).resolve()) if self.cache_dir else None,
            "calibration": str(Path(self.calibration).resolve()),
            "directory": str(Path(self.directory).resolve()),
            "compiler": str(_adapter_path(self.compiler)),
            "timeout_s": _timeout(self.timeout_s),
        }


def _validation_count(count):
    if type(count) is not int or not 1 <= count <= 1024:
        raise ValueError("validation_samples must be an integer from 1 to 1024")


def check_dataset(path, shape, count=1, *, minimum=1024):
    """Validate the complete dataset and return its read-only memory map."""
    import numpy as np

    _validation_count(count)
    try:
        data = np.lib.format.open_memmap(path, mode="r")
    except (EOFError, ValueError) as error:
        raise ValueError("Expected a valid calibration .npy file") from error
    if (
        data.dtype != np.float32
        or data.ndim != 4
        or data.shape[1:] != tuple(shape[1:])
        or len(data) < max(minimum, count)
    ):
        raise ValueError(
            f"Expected at least {max(minimum, count)} float32 calibration samples of shape {shape[1:]}"
        )
    for i in range(0, len(data), 16):
        if not np.isfinite(data[i : i + 16]).all():
            raise ValueError(f"Nonfinite calibration input at block {i}")
    return data


def _rewrite(module):
    import copy

    import torch

    from .operator_support import _target

    # Copy the FX graph but share read-only weights with the captured module.
    rewritten = torch.fx.GraphModule(module, copy.deepcopy(module.graph))
    aten = torch.ops.aten
    copies = {
        aten.view_copy.default: aten.reshape.default,
        aten.permute_copy.default: aten.permute.default,
        aten.slice_copy.Tensor: aten.slice.Tensor,
    }
    for node in rewritten.graph.nodes:
        if node.op == "call_function":
            op = _target(node)
            node.target = copies.get(op, op)
    rewritten.recompile()
    rewritten.training = False
    return rewritten


def _compare(reference, outputs, stage):
    import numpy as np

    if len(reference) != len(outputs):
        raise ValueError(f"{stage} output count mismatch")
    maximum = 0.0
    for index, (expected, output) in enumerate(zip(reference, outputs, strict=True)):
        if (
            output.dtype != np.float32
            or expected.dtype != np.float32
            or expected.shape != output.shape
            or not np.isfinite(expected).all()
            or not np.isfinite(output).all()
        ):
            raise ValueError(f"{stage} output {index} must be finite float32 with matching shape")
        if not np.allclose(output, expected, rtol=1e-4, atol=1e-4):
            raise ValueError(f"{stage} output {index} differs from the original Edge graph")
        maximum = max(maximum, float(np.max(np.abs(output - expected))))
    return maximum


def _strip_stack_traces(model):
    # Torch's debug stack trace embeds the exporting venv and source path.
    # Preserve all other metadata, including node names used for stream mapping.
    for node in model.graph.node:
        for prop in list(node.metadata_props):
            if prop.key == "pkg.torch.onnx.stack_trace":
                node.metadata_props.remove(prop)


def export_onnx(module, samples, path):
    import onnx
    import onnxruntime as ort
    import torch
    from torch.utils._pytree import tree_leaves

    def evaluate(graph, x):
        return [y.detach().numpy().copy() for y in tree_leaves(graph(x.clone()))]

    rewritten = _rewrite(module)
    checks = []
    session = None
    for row in samples:
        x = torch.from_numpy(row[None].copy())
        reference = evaluate(module, x)
        delta = _compare(reference, evaluate(rewritten, x), "ATen")
        if session is None:
            names = [f"out{i}" for i in range(len(reference))]
            torch.onnx.export(
                rewritten,
                (x.clone(),),
                path,
                input_names=["image"],
                output_names=names,
                opset_version=18,
                dynamo=True,
                external_data=False,
            )
            model = onnx.load(path, load_external_data=False)
            _strip_stack_traces(model)
            onnx.save(model, path)
            del model
            onnx.checker.check_model(str(path))
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        actual = session.run(names, {"image": x.numpy()})
        checks.append({"aten_max_abs": delta, "onnx_max_abs": _compare(reference, actual, "ONNX")})
    path.with_name("validation.json").write_text(json.dumps(checks, indent=2) + "\n")
    return names, [tuple(y.shape) for y in reference]


def probe(request):
    return check_compiler(request["compiler"], timeout_s=min(CHECK_TIMEOUT_S, request["timeout_s"]))


def tensor(shape):
    return {"dtype": "float32", "layout": "nc" if len(shape) == 2 else "nchw", "shape": list(shape)}


def compile_graph(module, request, shape):
    import torch

    directory = Path(request["directory"])
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Use an empty compilation directory: {directory}")
    info = request.get("probe") or probe(request)
    caps = info["capabilities"]
    minimum = caps["min_calibration_samples"]
    count = request["validation_samples"]
    data = check_dataset(request["calibration"], shape, count, minimum=minimum)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    with torch.no_grad():
        names, outputs = export_onnx(module, data[:count], path)
    tensors = {"image": tensor(shape)}
    for name, dims in zip(names, outputs, strict=True):
        port = tensor(dims)
        if port["layout"] not in caps["output_layouts"]:
            raise ValueError(f"Unsupported compiler output layout for {name}")
        tensors[name] = port
    options = dict(
        request,
        outputs=names,
        tensors=tensors,
        settings=caps["settings"],
    )
    provenance = {
        "compiler": info,
        "protocol": PROTOCOL_VERSION,
        "dependencies": versions(),
        "tensors": tensors,
        "opset": 18,
        "onnx_sha256": digest(path),
        "calibration_sha256": digest(Path(request["calibration"])),
        "executable_sha256": digest(Path(request["compiler"])),
    }
    return compile_or_reuse(options, provenance, invoke)
