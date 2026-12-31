# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Compiler validation and isolated process execution."""

import hashlib
import json
import math
import os
import signal
import subprocess
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

PROTOCOL_VERSION = 2
CHECK_TIMEOUT_S = 60


def _adapter_path(compiler):
    binary = compiler or os.environ.get("HAILO_HEF_COMPILER")
    if not binary:
        raise ValueError("Specify compiler= or set HAILO_HEF_COMPILER to a compiler adapter")
    # Preserve symlinks to virtual environment entry points.
    return Path(binary).expanduser().absolute()


def _timeout(seconds):
    if type(seconds) not in (int, float) or seconds <= 0 or not math.isfinite(seconds):
        raise ValueError("timeout_s must be a positive finite number")
    return seconds


class CompilerError(RuntimeError):
    """A probe, compiler process or deadline failed. Diagnostics stay local."""

    def __init__(self, stage, message):
        self.stage = stage
        super().__init__(message)


def _run(executable, argument, directory, timeout_s, *, probe=False, verbose=False):
    # Keep the user's device selection. The adapter owns its Python and CUDA stacks.
    keep = ("HOME", "LANG", "LC_ALL", "TMPDIR", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS")
    env = {key: os.environ[key] for key in keep if key in os.environ}
    env.update(PATH=os.pathsep.join((str(executable.parent), os.defpath)), PYTHONNOUSERSITE="1")
    log = directory / "compiler.log"
    context = " during compiler check" if probe else ", see compiler.log in the output directory"
    with (
        log.open("wb") as diagnostics,
        subprocess.Popen(
            [str(executable), str(argument)],
            cwd=directory,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if probe else diagnostics,
            stderr=diagnostics,
            env=env,
            start_new_session=True,
        ) as process,
    ):
        try:
            output, _ = process.communicate(timeout=timeout_s)
        except BaseException as error:
            # A compiler may start its own workers. Stop those on cancellation too.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            if isinstance(error, subprocess.TimeoutExpired):
                raise CompilerError(
                    "timeout", f"Compiler timed out after {timeout_s}s{context}"
                ) from error
            raise
    if process.returncode:
        if probe and verbose:
            with log.open("rb") as diagnostics:
                diagnostics.seek(max(0, log.stat().st_size - 2048))
                context += " " + diagnostics.read().decode(errors="replace").strip()
        elif probe:
            context += (
                ". Check the SDK and GPU locally with executorch-hailo check-compiler --verbose"
            )
        stage = "probe" if probe else "compilation"
        if not probe:
            with suppress(OSError, ValueError, AttributeError):
                failed = json.loads((directory / "failure.json").read_bytes()).get("stage")
                if failed in ("request", "initialization", "compilation"):
                    stage = failed
        raise CompilerError(stage, f"Compiler exited with {process.returncode} ({stage}){context}")
    return output


def _executable(compiler):
    executable = _adapter_path(compiler)
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise FileNotFoundError(f"Compiler executable unavailable: {executable}")
    return executable


def _response(data, source):
    try:
        result = json.loads(data)
    except (ValueError, UnicodeError) as error:
        raise ValueError(f"Invalid JSON from {source}") from error
    version = result.get("version") if isinstance(result, dict) else None
    if type(version) is not int or version != PROTOCOL_VERSION:
        raise ValueError(f"Expected protocol version {PROTOCOL_VERSION} from {source}")
    return result


def check_compiler(
    compiler: Path | None = None, *, timeout_s: float = CHECK_TIMEOUT_S, verbose: bool = False
) -> dict:
    """Probe the compiler without a model. Only request verbose diagnostics in a private session."""
    executable = _executable(compiler)
    with TemporaryDirectory(prefix="hailo-check-") as temp:
        output = _run(
            executable, "--check", Path(temp), _timeout(timeout_s), probe=True, verbose=verbose
        )
    info = _response(output, "compiler --check")
    for key in ("adapter", "adapter_version", "compiler_version"):
        if not isinstance(info.get(key), str) or not info[key].strip():
            raise ValueError(f"Missing {key} in compiler --check response")
    if info.get("target") != "hailo8l":
        raise ValueError("Expected compiler target hailo8l")
    fields = ["version", "adapter", "adapter_version", "compiler_version", "target"]
    cap = info.get("capabilities")
    if not isinstance(cap, dict) or cap.get("input") != {
        "dtype": "float32",
        "layout": "nchw",
        "batch": 1,
    }:
        raise ValueError("Compiler must support float32 NCHW batch one")
    if type(cap["input"]["batch"]) is not int:
        raise ValueError("Invalid compiler batch")
    minimum = cap.get("min_calibration_samples")
    layouts = cap.get("output_layouts")
    settings = cap.get("settings")
    if (
        type(minimum) is not int
        or minimum < 1
        or not isinstance(layouts, list)
        or not layouts
        or any(x not in ("nc", "nchw") for x in layouts)
        or not isinstance(settings, dict)
        or any(type(x) not in (int, bool) for x in settings.values())
    ):
        raise ValueError("Invalid compiler capabilities")

    if "dependencies" in info:
        deps = info["dependencies"]
        if not isinstance(deps, dict) or any(not isinstance(v, str) for v in deps.values()):
            raise ValueError("Invalid compiler dependencies")
        fields.append("dependencies")
    if verbose:
        return info
    result = {key: info[key] for key in fields}
    result["capabilities"] = {
        key: cap[key] for key in ("input", "min_calibration_samples", "output_layouts", "settings")
    }
    return result


def invoke(request):
    """An external adapter reads request.json and writes network.hef and streams.json."""
    directory = Path(request["directory"])
    executable = _executable(request["compiler"])
    spec = directory / "request.json"
    spec.write_text(json.dumps(specification(request), indent=2))
    _run(executable, spec, directory, _timeout(request["timeout_s"]))
    return read_result(directory, request)


def specification(request):
    return {
        "version": PROTOCOL_VERSION,
        "onnx": "graph.onnx",
        "input": "image",
        "outputs": request["outputs"],
        "calibration": request["calibration"],
        "tensors": request["tensors"],
        "settings": request["settings"],
        "target": "hailo8l",
    }


def read_result(directory, request):
    try:
        hef = (directory / "network.hef").read_bytes()
        streams = _response((directory / "streams.json").read_bytes(), "streams.json")
    except OSError as error:
        raise ValueError("Missing compiler result") from error
    if json.dumps(streams.get("tensors"), sort_keys=True) != json.dumps(
        request["tensors"], sort_keys=True
    ):
        raise ValueError("Compiler returned inconsistent tensor metadata")
    if not hef or hashlib.sha256(hef).hexdigest() != streams.get("sha256"):
        raise ValueError("HEF digest mismatch")
    mapping = streams.get("outputs")
    if not isinstance(mapping, dict) or set(mapping) != set(request["outputs"]):
        raise ValueError("Expected one stream per ONNX output")
    layers = [mapping[name] for name in request["outputs"]]
    if not all(
        isinstance(layer, str)
        and layer.strip()
        and layer.isascii()
        and len(layer) < 128
        and "\0" not in layer
        for layer in layers
    ) or len(set(layers)) != len(layers):
        raise ValueError("Expected distinct named streams")
    return hef, layers
