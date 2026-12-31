# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Compile one static image network. The README links each SDK call to Hailo Model Zoo."""

import hashlib
import json
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PROTOCOL = 2
MIN_SAMPLES = 1024
SETTINGS = {"optimization_level": 2, "compression_level": 0}
CAPABILITIES = {
    "input": {"dtype": "float32", "layout": "nchw", "batch": 1},
    "output_layouts": ["nc", "nchw"],
    "min_calibration_samples": MIN_SAMPLES,
    "settings": SETTINGS,
}
TARGET = "hailo8l"
DFC = "3.34.0"


def load_request(path):
    request = json.loads(path.read_bytes())
    if (
        not isinstance(request, dict)
        or type(request.get("version")) is not int
        or request["version"] != PROTOCOL
    ):
        raise ValueError("Expected compiler request version 2")
    if request.get("onnx") != "graph.onnx" or request.get("input") != "image":
        raise ValueError("Expected graph.onnx with an image input")
    outputs = request.get("outputs")
    if (
        not isinstance(outputs, list)
        or not outputs
        or not all(isinstance(value, str) and value.strip() for value in outputs)
        or len(set(outputs)) != len(outputs)
    ):
        raise ValueError("Expected distinct ONNX output names")
    calibration = request.get("calibration")
    if not isinstance(calibration, str) or not Path(calibration).is_absolute():
        raise ValueError("Expected an absolute calibration path")
    for file in (path.parent / request["onnx"], Path(calibration)):
        if not file.is_file():
            raise FileNotFoundError(file)
    verify_contract(request)
    return request


def verify_contract(request):
    if (
        request.get("settings") != SETTINGS
        or any(type(v) is not int for v in request["settings"].values())
        or request.get("target") != TARGET
    ):
        raise ValueError("Unsupported compiler settings or target")
    tensors = request.get("tensors")
    outputs = request["outputs"]
    if "image" in outputs or not isinstance(tensors, dict) or set(tensors) != {"image", *outputs}:
        raise ValueError("Expected tensor metadata for every graph endpoint")
    for name, port in tensors.items():
        shape = port.get("shape") if isinstance(port, dict) else None
        if (
            not isinstance(shape, list)
            or len(shape) not in (2, 4)
            or any(type(d) is not int or d < 1 for d in shape)
            or shape[0] != 1
            or (name == "image" and len(shape) != 4)
            or port.get("dtype") != "float32"
            or port.get("layout") != ("nchw" if len(shape) == 4 else "nc")
        ):
            raise ValueError(f"Invalid logical tensor for {name}")


def verify_graph(request, data):
    import onnx

    graph = onnx.load(request["onnx"], load_external_data=False).graph
    if [x.name for x in graph.input] != ["image"] or [y.name for y in graph.output] != request[
        "outputs"
    ]:
        raise ValueError("ONNX endpoints do not match request")
    for port in [*graph.input, *graph.output]:
        tensor = port.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if (
            tensor.elem_type != onnx.TensorProto.FLOAT
            or shape != request["tensors"][port.name]["shape"]
        ):
            raise ValueError(f"ONNX tensor mismatch for {port.name}")
    if list(data.shape[1:]) != request["tensors"]["image"]["shape"][1:]:
        raise ValueError("Calibration shape does not match image")


def stream_names(layers, outputs):
    """Map each ONNX output to a single upstream layer in the translated graph."""
    if not isinstance(layers, dict):
        raise ValueError("Expected a DFC layer mapping")
    output_layers = []
    for layer in layers.values():
        if not isinstance(layer, dict):
            raise ValueError("Invalid DFC layer")
        if layer.get("type") != "output_layer":
            continue
        names, inputs = layer.get("original_names"), layer.get("input")
        if not isinstance(names, list) or not isinstance(inputs, list) or len(inputs) != 1:
            raise ValueError("Expected original names and a single input on each DFC output")
        output_layers.append((names, inputs[0]))
    streams = {}
    for name in outputs:
        matches = [stream for names, stream in output_layers if name in names]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one DFC output for {name}")
        stream = matches[0]
        if not isinstance(stream, str) or not stream.strip() or stream in streams.values():
            raise ValueError(f"Invalid or duplicate DFC stream for {name}")
        streams[name] = stream
    if len(streams) != len(output_layers):
        raise ValueError("Unexpected DFC output layer count")
    return streams


def initialize(*, probe=False):
    try:
        sdk = version("hailo-dataflow-compiler")
    except PackageNotFoundError as error:
        raise RuntimeError(
            f"Install DFC {DFC} from your local SDK wheel using bootstrap.sh"
        ) from error
    if sdk != DFC:
        raise RuntimeError(f"Expected DFC {DFC}, found {sdk}")
    from hailo_sdk_client import ClientRunner

    runner = ClientRunner(hw_arch=TARGET)
    info = {
        "version": PROTOCOL,
        "capabilities": CAPABILITIES,
        "adapter": "executorch-hailo-dfc",
        "adapter_version": version("executorch-hailo-dfc"),
        "compiler_version": sdk,
        "target": TARGET,
    }
    # Keep every TensorFlow device query in the short-lived check process.
    # The compiler manages CUDA initialization in its own optimization workers.
    if probe:
        import tensorflow as tf

        devices = tf.config.list_physical_devices("GPU")
        if not devices:
            raise RuntimeError(
                "This adapter requires a visible CUDA GPU. Check CUDA_VISIBLE_DEVICES."
            )
        for device in devices:
            tf.config.experimental.set_memory_growth(device, True)
        with tf.device("/GPU:0"):
            product = tf.matmul(tf.ones((2, 2)), tf.ones((2, 2)))
        if "GPU:0" not in product.device or product.numpy()[0, 0] != 2:
            raise RuntimeError("TensorFlow failed to run a matrix multiplication on GPU:0")
        info["tensorflow"] = tf.__version__
        info["dependencies"] = {p: version(p) for p in ("numpy", "onnx", "tensorflow")}
    return runner, info


def compile_model(request, runner):
    import numpy as np

    data = np.load(request["calibration"], mmap_mode="r", allow_pickle=False)
    if (
        not isinstance(data, np.ndarray)
        or data.ndim != 4
        or data.dtype != np.float32
        or len(data) < MIN_SAMPLES
    ):
        raise ValueError("Expected at least 1024 NCHW float32 calibration samples")
    verify_graph(request, data)
    for i in range(0, len(data), 16):
        if not np.isfinite(data[i : i + 16]).all():
            raise ValueError("Nonfinite calibration input")
    runner.translate_onnx_model(
        request["onnx"],
        "vision",
        start_node_names=[request["input"]],
        end_node_names=request["outputs"].copy(),
    )
    # Infer stream names here. The runtime resolves them against the compiled HEF.
    streams = stream_names(runner.get_hn()["layers"], request["outputs"])
    runner.save_har("translated.har")
    runner.load_model_script(
        "model_optimization_flavor(optimization_level={optimization_level}, "
        "compression_level={compression_level})\n".format(**SETTINGS)
    )
    runner.optimize(np.ascontiguousarray(data.transpose(0, 2, 3, 1)))
    runner.save_har("quantized.har")
    binary = runner.compile()
    if not binary:
        raise RuntimeError("DFC returned an empty HEF")
    Path("network.hef").write_bytes(binary)
    response = {
        "version": PROTOCOL,
        "tensors": request["tensors"],
        "sha256": hashlib.sha256(binary).hexdigest(),
        "outputs": streams,
    }
    Path("streams.json").write_text(json.dumps(response, indent=2) + "\n")


def main(argument):
    if argument == "--check":
        # Native SDK libraries can write to fd 1. Reserve the original pipe for JSON.
        with os.fdopen(os.dup(1), "w") as result:
            os.dup2(2, 1)
            _, info = initialize(probe=True)
            print(json.dumps(info), file=result)
        return
    path = Path(argument).absolute()
    os.chdir(path.parent)
    phase = "request"
    try:
        spec = load_request(path)
        phase = "initialization"
        runner, info = initialize()
        print(json.dumps(info))
        phase = "compilation"
        compile_model(spec, runner)
    except Exception:
        Path("failure.json").write_text(json.dumps({"stage": phase}))
        raise


if __name__ == "__main__":
    main(sys.argv[1])
