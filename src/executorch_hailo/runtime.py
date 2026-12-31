# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Registration is explicit to avoid loading a device library on the compiler host."""

import ctypes
import os
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

VERSION = "0.1.0"
ABI = 2
HAILORT = "4.24.0"
_NAME = "libexecutorch_hailo.so"
_lock = threading.Lock()
_library = None


def _resolve(path):
    explicit = path if path is not None else os.environ.get("EXECUTORCH_HAILO_LIBRARY")
    if explicit is None and _library is not None:
        return Path(_library._name)
    if explicit is not None:
        choices = [Path(explicit).expanduser()]
    else:
        choices = [Path(sys.prefix) / "lib" / _NAME]
        src = Path(__file__).resolve().parent.parent
        if src.name == "src" and (src.parent / "CMakeLists.txt").is_file():
            choices.append(src.parent / "build" / _NAME)
        choices.append(Path("/usr/local/lib") / _NAME)
    for choice in choices:
        if choice.is_file():
            return choice.resolve()
    raise FileNotFoundError(
        f"Install the native runtime or set EXECUTORCH_HAILO_LIBRARY. Tried {choices}"
    )


def _versions(lib):
    def version(symbol):
        fn = getattr(lib, symbol)
        fn.restype = ctypes.c_char_p
        return fn().decode("ascii")

    try:
        lib.et_hailo_abi_version.restype = ctypes.c_uint
        return {
            "abi": lib.et_hailo_abi_version(),
            "delegate": version("et_hailo_version"),
            "sdk": version("et_hailo_sdk_version"),
            "hailort": version("et_hailo_hailort_version"),
        }
    except (AttributeError, UnicodeError) as error:
        raise RuntimeError(
            "Missing or invalid HailoDelegate C API. Rebuild the delegate"
        ) from error


def register(path=None):
    import executorch.version
    from executorch.runtime import Runtime

    global _library
    with _lock:
        runtime = Runtime.get()
        file = _resolve(path)
        if _library is not None:
            if Path(_library._name) != file:
                raise RuntimeError("HailoDelegate is already registered from a different library")
            if "HailoDelegate" not in runtime.backend_registry.registered_backend_names:
                raise RuntimeError("Python and the delegate must share one ExecuTorch registry")
            return runtime
        try:
            lib = ctypes.CDLL(str(file))
        except OSError as error:
            raise OSError(
                f"Cannot load {file}. Check shared ExecuTorch, HailoRT and libcrypto. {error}"
            ) from error
        versions = _versions(lib)
        for key, expected in {
            "abi": ABI,
            "delegate": VERSION,
            "sdk": executorch.version.__version__,
            "hailort": HAILORT,
        }.items():
            if versions[key] != expected:
                raise RuntimeError(
                    f"HailoDelegate {key} version mismatch. Expected {expected}, got {versions[key]}"
                )
        for symbol in ("et_hailo_register", "et_hailo_profile_begin", "et_hailo_profile_end"):
            if not hasattr(lib, symbol):
                raise RuntimeError(
                    f"Missing HailoDelegate C API symbol {symbol}. Rebuild the delegate"
                )
        if lib.et_hailo_register() != 0:
            raise RuntimeError("Could not register HailoDelegate. Check for duplicate registration")
        # Keep the DSO alive once the C++ registry has taken the backend pointer.
        _library = lib
        if "HailoDelegate" not in runtime.backend_registry.registered_backend_names:
            raise RuntimeError(
                "Check that Python and the delegate link the same shared ExecuTorch library"
            )
        return runtime


def doctor(path=None, *, device=False, verbose=False):
    """Check registration. Probe hardware only on explicit request."""
    result = {"package": VERSION, "registered": False}
    try:
        import executorch.version

        result["executorch"] = executorch.version.__version__
        runtime = register(path)
        result.update(_versions(_library), registered=True)
        if verbose:
            result["library"] = str(_library._name)
        if device:
            result["device"] = runtime.backend_registry.is_available("HailoDelegate")
    except (OSError, RuntimeError, ImportError) as error:
        if verbose:
            result["error"] = str(error)
        elif isinstance(error, ImportError):
            result["error"] = "Cannot import ExecuTorch. Check the shared CPU SDK"
        elif isinstance(error, FileNotFoundError):
            result["error"] = "Native delegate not found. Install the runtime or use --library"
        elif isinstance(error, OSError):
            result["error"] = "Cannot load delegate. Check shared ExecuTorch, HailoRT and libcrypto"
        else:
            result["error"] = "Runtime check failed. Use --verbose for local diagnostics"
    return result


class _Profile(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint64)
        for name in (
            "calls",
            "frames",
            "input_ns",
            "inference_ns",
            "output_ns",
            "input_bytes",
            "output_bytes",
            "direct_input_bytes",
            "direct_output_bytes",
        )
    ]


@contextmanager
def profile(path=None):
    """Collect successful delegate calls on this thread. Read the dict after exit."""
    register(path)
    counters = _Profile()
    report = {}
    if _library.et_hailo_profile_begin() != 0:
        raise RuntimeError("A Hailo profile is already active on this thread")
    try:
        yield report
    finally:
        if _library.et_hailo_profile_end(ctypes.byref(counters)) != 0:
            raise RuntimeError("End the Hailo profile on the thread that started it")
        report.update({name: getattr(counters, name) for name, _ in counters._fields_})
