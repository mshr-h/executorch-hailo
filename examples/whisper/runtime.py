# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Register only the native components required by the chosen encoder."""

import ctypes
import os
import sys
import threading
from pathlib import Path

_lock = threading.Lock()
_kernels = None


def register_decoder():
    import executorch.version
    from executorch.runtime import Runtime

    global _kernels
    runtime = Runtime.get()
    with _lock:
        if _kernels is not None:
            return runtime
        name = "libwhisper_kernels.so"
        explicit = os.getenv("WHISPER_KERNEL_LIBRARY")
        paths = (
            [Path(explicit)]
            if explicit
            else [
                Path(sys.prefix) / "lib" / name,
                Path(__file__).resolve().parents[2] / "build" / "examples" / "whisper" / name,
            ]
        )
        path = next((f.resolve() for f in paths if f.is_file()), None)
        if not path:
            raise FileNotFoundError("Build the Whisper example and set WHISPER_KERNEL_LIBRARY")
        try:
            lib = ctypes.CDLL(str(path))
            lib.et_whisper_sdk_version.restype = ctypes.c_char_p
            lib.et_whisper_encoder.argtypes = [ctypes.c_char_p]
            register = lib.et_whisper_register
        except (OSError, AttributeError) as error:
            raise RuntimeError(
                "Set WHISPER_KERNEL_LIBRARY to the built libwhisper_kernels.so"
            ) from error
        if lib.et_whisper_sdk_version() != executorch.version.__version__.encode():
            raise RuntimeError("Whisper kernel and ExecuTorch versions do not match")
        if (
            register()
            or "et_hailo::whisper_decode.out" not in runtime.operator_registry.operator_names
        ):
            raise RuntimeError("Could not register the Whisper decoder in this runtime")
        _kernels = lib
    return runtime


def open_program(path, library, timeout_ms):
    runtime = register_decoder()
    kind = _kernels.et_whisper_encoder(os.fsencode(path))
    if kind not in (0, 1):
        raise ValueError("Expected a Whisper PTE with a supported encoder")
    backend = ("XnnpackBackend", "HailoDelegate")[kind]
    if backend == "HailoDelegate":
        from executorch_hailo import register

        program = register(library).load_program(
            path, backend_options={backend: {"timeout_ms": timeout_ms}}
        )
    elif backend not in runtime.backend_registry.registered_backend_names:
        raise RuntimeError("The CPU encoder requires an ExecuTorch runtime with XNNPACK")
    else:
        program = runtime.load_program(path)
    return program, backend
