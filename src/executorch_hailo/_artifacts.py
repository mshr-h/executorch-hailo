# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Private compiler results, content-addressed reuse and build manifests."""

import hashlib
import json
import shutil
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

from ._protocol import read_result, specification
from .runtime import VERSION

_FILES = ("network.hef", "streams.json")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def versions():
    packages = ("executorch", "torch", "onnx", "onnxruntime", "onnxscript", "numpy")
    return {
        "python": sys.version.split()[0],
        "executorch-hailo": VERSION,
        **{p: version(p) for p in packages},
    }


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def _hashes(path):
    return {f: digest(path / f) for f in _FILES}


def compile_or_reuse(request, provenance, invoke):
    out = Path(request["directory"])
    key = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    cache = Path(request["cache_dir"]) / key if request.get("cache_dir") else None
    hit = cache is not None and cache.exists()
    if hit:
        record = json.loads((cache / "entry.json").read_bytes())
        _write(out / "request.json", specification(request))
        for f in _FILES:
            shutil.copyfile(cache / f, out / f)
        if record != {"key": key, "files": _hashes(out)}:
            raise ValueError("Compiler cache checksum mismatch")
        result = read_result(out, request)
    else:
        result = invoke(request)
        if cache:
            cache.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
                stage = Path(tmp)
                for f in _FILES:
                    shutil.copyfile(out / f, stage / f)
                _write(stage / "entry.json", {"key": key, "files": _hashes(stage)})
                try:
                    stage.rename(cache)
                except OSError:
                    if not cache.is_dir():
                        raise
    _write(
        out / "manifest.json",
        dict(
            provenance,
            cache_hit=hit,
            cache_key=key,
            files=_hashes(out),
            validation_samples=request["validation_samples"],
        ),
    )
    return result


def finish_manifest(root, program, parts):
    """Record the exact serialized PTE. File names are relative to the build."""
    path = root / "manifest.json"
    builds = {}
    for part in parts:
        m = part / "manifest.json"
        builds[str(part.relative_to(root))] = json.loads(m.read_bytes())
    data = next(iter(builds.values())) if parts == [root] else {"partitions": builds}
    data["pte_sha256"] = hashlib.sha256(program.buffer).hexdigest()
    data["backends"] = [
        d.id for p in program.executorch_program.execution_plan for d in p.delegates
    ]
    _write(path, data)
