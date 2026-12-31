# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Logical HEF ports and explicit inspection in a HailoRT environment."""

import json
import math
import shutil
import subprocess
import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

from ._metadata import MAX_BATCH_SIZE, MAX_BYTES, Port


def _check_batch(batch_size):
    if type(batch_size) is not int or not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise ValueError(f"Expected batch_size in [1, {MAX_BATCH_SIZE}]")


@dataclass(frozen=True)
class Stream:
    name: str
    shape: tuple[int, ...]

    def __post_init__(self):
        if (
            not isinstance(self.name, str)
            or not self.name
            or not self.name.isascii()
            or len(self.name) >= 128
            or "\0" in self.name
        ):
            raise ValueError("Invalid Hailo stream name")
        if (
            len(self.shape) not in (2, 4)
            or self.shape[0] != 1
            or any(type(d) is not int or d < 1 for d in self.shape)
            or math.prod(self.shape) > MAX_BYTES // 4
        ):
            raise ValueError("Expected a fixed rank-2 or rank-4 stream with batch 1")


@dataclass(frozen=True)
class Nms:
    classes: int
    limit: int
    name: str = ""

    def __post_init__(self):
        if any(type(d) is not int or not 1 <= d <= 4096 for d in (self.classes, self.limit)):
            raise ValueError("Invalid NMS dimensions")


@dataclass(frozen=True)
class FcrHef:
    """Named FCR or mixed FCR/NHWC ports in argument order. Host tensors use BHWC."""

    path: Path
    inputs: tuple[Stream, ...]
    outputs: tuple[Stream, ...]

    def __post_init__(self):
        ports = self.inputs + self.outputs
        if (
            not self.inputs
            or not self.outputs
            or any(len(s.shape) != 4 for s in ports)
            or len({s.name for s in ports}) != len(ports)
        ):
            raise ValueError("Expected distinct named 4-D FCR inputs and outputs")

    def request(self):
        return {
            "path": str(self.path.resolve()),
            "fcr_inputs": [asdict(s) for s in self.inputs],
            "outputs": [asdict(s) for s in self.outputs],
        }


@dataclass(frozen=True)
class Hef:
    """The streams in a HEF describe one frame, independent of the PTE batch."""

    path: Path
    image: tuple[int, int, int, int]
    outputs: tuple[Stream, ...] | Nms
    input_name: str = ""
    all_uint8: bool | None = None  # Unknown for manually declared streams.

    def __post_init__(self):
        if (
            len(self.image) != 4
            or self.image[0] != 1
            or any(type(d) is not int or d < 1 for d in self.image)
            or math.prod(self.image) > MAX_BYTES // 4
        ):
            raise ValueError("Expected batch 1 and a fixed positive NCHW image shape")
        if not isinstance(self.outputs, Nms) and (
            not self.outputs or len({s.name for s in self.outputs}) != len(self.outputs)
        ):
            raise ValueError("Expected distinct, named outputs")

    @classmethod
    def inspect(cls, path, *, python=sys.executable):
        """Use HailoRT to inspect stream names, shapes and formats without opening a device."""
        # HailoRT 4.24 exposes the HEF architecture in its CLI and C++ API only.
        if cli := shutil.which("hailortcli"):
            result = subprocess.run(
                [cli, "parse-hef", str(Path(path).resolve()), "--parse-vstreams=0"],
                capture_output=True,
                text=True,
                check=False,
            )
            prefix = "Architecture HEF was compiled for: "
            arch = [
                s.removeprefix(prefix) for s in result.stdout.splitlines() if s.startswith(prefix)
            ]
            if result.returncode or len(arch) != 1:
                raise ValueError("Cannot verify HEF architecture with hailortcli parse-hef")
            if arch[0] != "HAILO8L":
                raise ValueError(f"Expected a HAILO8L HEF, got {arch[0]}")
        else:
            warnings.warn(
                "hailortcli unavailable. HEF architecture will be checked at runtime.", stacklevel=2
            )
        cmd = [str(python), str(Path(__file__).with_name("_streams.py")), str(path)]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode:
            detail = result.stderr.strip().splitlines()
            raise ValueError(
                f"Cannot inspect HEF with {python}. {detail[-1] if detail else 'Check HailoRT'}"
            )
        return cls._from_description(path, json.loads(result.stdout))

    @classmethod
    def _from_description(cls, path, description):
        if "fcr_inputs" in description:
            return FcrHef(
                Path(path), _outputs(description["fcr_inputs"]), _outputs(description["outputs"])
            )
        return cls(
            Path(path),
            tuple(description["image"]),
            _outputs(description["outputs"]),
            description["input_name"],
            description.get("all_uint8"),
        )

    def request(self):
        return {
            "path": str(Path(self.path).resolve()),
            "image": self.image,
            "input_name": self.input_name,
            "all_uint8": self.all_uint8,
            "outputs": asdict(self.outputs)
            if isinstance(self.outputs, Nms)
            else [asdict(s) for s in self.outputs],
        }


def _outputs(out):
    if isinstance(out, dict):
        return Nms(**out)
    return tuple(Stream(s["name"], tuple(s["shape"])) for s in out)


def check_io(source, layout, quantized):
    if layout not in ("nchw", "nhwc") or type(quantized) is not bool:
        raise ValueError("Expected input_layout nchw or nhwc and a bool quantized option")
    if (quantized or layout == "nhwc") and not isinstance(source, Hef):
        raise ValueError("Raw or NHWC input requires an image HEF")
    if quantized and (layout != "nhwc" or isinstance(source.outputs, Nms)):
        raise ValueError("Raw uint8 requires NHWC input and ordinary image or NC outputs")
    if quantized and source.all_uint8 is False:
        raise ValueError("Raw uint8 requires UINT8 on every HEF input and output stream")
    return layout


def _ports(network, batch, input_layout, quantized):
    """Use one logical tensor contract for the export marker and the native delegate."""
    _check_batch(batch)
    check_io(network, input_layout, quantized)

    def port(name, shape, layout):
        dims = (batch, *shape[1:])
        if layout == "nhwc":
            dims = (batch, *shape[2:], shape[1])
        if math.prod(dims) > MAX_BYTES // 4:
            raise ValueError("Invalid stream size")
        return Port(layout, dims, name, quantized=quantized)

    def stream(s):
        if isinstance(network, FcrHef):
            layout = "fcr"
        elif len(s.shape) == 2:
            layout = "nc"
        else:
            layout = "nhwc" if quantized else "nchw"
        return port(s.name, s.shape, layout)

    if isinstance(network, FcrHef):
        inputs = tuple(map(stream, network.inputs))
    else:
        inputs = (port(network.input_name, network.image, input_layout),)
    outputs = network.outputs
    if isinstance(outputs, Nms):
        return inputs, (
            Port("nms", (batch, outputs.limit, 6), outputs.name, outputs.classes),
            Port("count", (batch,)),
        )
    return inputs, tuple(map(stream, outputs))


def _port_spec(inputs, outputs):
    # Include stream identity so that same-shaped ports cannot silently swap places.
    return json.dumps(
        {
            "inputs": [asdict(p) for p in inputs],
            "outputs": [asdict(p) for p in outputs],
        }
    )
