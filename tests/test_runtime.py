# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

import os
from pathlib import Path

import pytest
import torch

from executorch_hailo import profile, register


@pytest.fixture
def runtime():
    if not os.environ.get("EXECUTORCH_HAILO_LIBRARY"):
        pytest.skip("Set EXECUTORCH_HAILO_LIBRARY for native tests")
    return register()


@pytest.mark.hardware
def test_real_program(runtime):
    path = os.environ.get("HAILO_TEST_CLASSIFIER")
    if not path:
        pytest.skip("Set HAILO_TEST_CLASSIFIER to a compiled 224x224 classifier")
    assert runtime.backend_registry.is_available("HailoDelegate")
    image = torch.randn(1, 3, 224, 224)
    a = runtime.load_program(Path(path))
    b = runtime.load_program(
        Path(path).read_bytes(),
        backend_options={"HailoDelegate": {"timeout_ms": 10000, "direct_io": 0}},
    )
    m = a.load_method("forward")
    second = b.load_method("forward")
    with profile() as stats:
        (expected,) = m.execute([image])
    assert stats["calls"] > 0
    assert expected.shape == (1, 1000) and expected.isfinite().all()
    for method in (second, m):
        (other,) = method.execute([image])
        torch.testing.assert_close(other, expected, atol=1e-5, rtol=1e-5)
    with pytest.raises((RuntimeError, ValueError)):
        m.execute([image.double()])
    with pytest.raises((RuntimeError, ValueError)):
        m.execute([torch.zeros(1, 224, 224, 3)])
    # A contiguous view can still start between float32 boundaries.
    buffer = bytearray(image.nbytes + 1)
    unaligned = torch.frombuffer(buffer, dtype=image.dtype, offset=1).view_as(image)
    for method in (m, second):
        with pytest.raises(RuntimeError, match=r"\b0x12\b"):
            method.execute([unaligned])


@pytest.mark.hardware
@pytest.mark.parametrize("batch", [1, 4])
def test_timeout(runtime, batch, capfd):
    from executorch_hailo.lowering import rebatch

    path = os.environ.get("HAILO_TEST_CLASSIFIER")
    if not path:
        pytest.skip("Set HAILO_TEST_CLASSIFIER")
    source = path if batch == 1 else rebatch(path, batch_size=batch).buffer
    p = runtime.load_program(source, backend_options={"HailoDelegate": {"timeout_ms": 1}})
    method = p.load_method("forward")
    image = torch.zeros(batch, 3, 224, 224)
    # ExecuTorch reports AccessFailed for the transfer, then InvalidState.
    with pytest.raises(RuntimeError, match=r"\b0x22\b"):
        method.execute([image])
    assert "HAILO_TIMEOUT" in capfd.readouterr().err
    with pytest.raises(RuntimeError, match=r"\b0x2\b"):
        method.execute([image])
    del method, p
    fresh = runtime.load_program(source)
    (logits,) = fresh.load_method("forward").execute([image])
    assert logits.shape == (batch, 1000) and logits.isfinite().all()


@pytest.mark.hardware
def test_batched_classifier(runtime):
    from executorch_hailo.lowering import rebatch

    path = os.environ.get("HAILO_TEST_CLASSIFIER")
    if not path:
        pytest.skip("Set HAILO_TEST_CLASSIFIER")
    program = runtime.load_program(rebatch(path, batch_size=3).buffer)
    method = program.load_method("forward")
    original = runtime.load_program(path)
    single = original.load_method("forward")
    image = torch.randn(3, 3, 224, 224)
    expected = torch.cat([single.execute([x[None]])[0] for x in image])
    for order in ([0, 1, 2], [2, 0, 1]):
        (actual,) = method.execute([image[order]])
        torch.testing.assert_close(actual, expected[order], atol=0, rtol=0)
    with pytest.raises((RuntimeError, ValueError)):
        method.execute([image[:1]])


@pytest.mark.native
def test_core_registration_is_isolated(tmp_path):
    import subprocess
    import sys

    if not os.environ.get("EXECUTORCH_HAILO_LIBRARY"):
        pytest.skip("Set EXECUTORCH_HAILO_LIBRARY for native tests")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import pytest
from executorch.runtime import Runtime
from executorch_hailo import register

rt = Runtime.get()
before = set(rt.operator_registry.operator_names)
assert register() is register() is rt
with pytest.raises(FileNotFoundError):
    register(sys.argv[1])
assert rt.operator_registry.operator_names == before
assert rt.backend_registry.registered_backend_names.count("HailoDelegate") == 1
""",
            str(tmp_path / "missing.so"),
        ],
        check=True,
    )


@pytest.mark.parametrize(
    "problem", ["abi", "sdk", "hailort", "delegate", "symbol", "begin", "end", "duplicate", None]
)
def test_explicit_registration(tmp_path, monkeypatch, problem):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import executorch.version
    from executorch.runtime import Runtime

    from executorch_hailo import runtime as plugin

    library = tmp_path / "private" / "lib.so"
    library.parent.mkdir()
    library.touch()
    other = tmp_path / "other.so"
    other.touch()
    monkeypatch.delenv("EXECUTORCH_HAILO_LIBRARY", raising=False)
    monkeypatch.setattr(plugin, "_library", None)
    names = []
    rt = SimpleNamespace(backend_registry=SimpleNamespace(registered_backend_names=names))
    monkeypatch.setattr(Runtime, "get", lambda: rt)
    versions = {
        "abi": plugin.ABI,
        "sdk": executorch.version.__version__.encode(),
        "hailort": plugin.HAILORT.encode(),
        "delegate": plugin.VERSION.encode(),
    }
    if problem in versions:
        versions[problem] = 0 if problem == "abi" else b"wrong"

    def init():
        if problem == "duplicate":
            return 1
        names.append("HailoDelegate")
        return 0

    lib = SimpleNamespace(_name=str(library), et_hailo_register=Mock(side_effect=init))
    for name in ("begin", "end"):
        if problem != name:
            setattr(lib, f"et_hailo_profile_{name}", Mock())
    for key, value in versions.items():
        if key == "delegate" and problem == "symbol":
            continue
        name = "et_hailo_version" if key == "delegate" else f"et_hailo_{key}_version"
        setattr(lib, name, Mock(return_value=value))
    loader = Mock(return_value=lib)
    monkeypatch.setattr(plugin.ctypes, "CDLL", loader)
    if problem:
        with pytest.raises(RuntimeError, match="mismatch|C API|duplicate"):
            register(library)
        assert plugin._library is None and not names
        return
    assert register(library) is register() is rt
    loader.assert_called_once()
    lib.et_hailo_register.assert_called_once()
    with pytest.raises(RuntimeError, match="different library"):
        register(other)
    with pytest.raises(FileNotFoundError):
        register(tmp_path / "absent")
    monkeypatch.setenv("EXECUTORCH_HAILO_LIBRARY", str(other))
    assert register(library) is rt
    with pytest.raises(RuntimeError, match="different library"):
        register()


def test_source_build_lookup(tmp_path, monkeypatch):
    from executorch_hailo import runtime as plugin

    monkeypatch.delenv("EXECUTORCH_HAILO_LIBRARY", raising=False)
    monkeypatch.setattr(plugin, "_library", None)
    monkeypatch.setattr(plugin.sys, "prefix", str(tmp_path))
    build = tmp_path / "build" / plugin._NAME
    build.parent.mkdir()
    build.touch()
    (tmp_path / "CMakeLists.txt").touch()
    module = "executorch_hailo/runtime.py"
    monkeypatch.setattr(plugin, "__file__", str(tmp_path / "src" / module))
    assert plugin._resolve(None) == build
    monkeypatch.setattr(plugin, "__file__", str(tmp_path / "site-packages" / module))
    monkeypatch.setattr(Path, "is_file", lambda path: path == build)
    with pytest.raises(FileNotFoundError):
        plugin._resolve(None)


def test_diagnostics(tmp_path, monkeypatch, capsys):
    import json
    import sys

    from executorch_hailo.__main__ import main

    args = ["executorch-hailo", "doctor", "--library", str(tmp_path / "missing.so")]
    for verbose in [False, True]:
        monkeypatch.setattr(sys, "argv", args + (["--verbose"] if verbose else []))
        with pytest.raises(SystemExit) as error:
            main()
        assert error.value.code == 1
        result = json.loads(capsys.readouterr().out)
        assert not result["registered"] and (str(tmp_path) in result["error"]) == verbose


def test_bad_library(tmp_path, monkeypatch):
    from executorch_hailo import runtime as plugin

    path = tmp_path / "invalid.so"
    path.write_bytes(b"bad")
    monkeypatch.setattr(plugin, "_library", None)
    with pytest.raises(OSError, match="Cannot load"):
        register(path)


@pytest.mark.hardware
@pytest.mark.parametrize("corrupt", ["version", "metadata", "hef"])
def test_native_rejects_corruption(runtime, corrupt, capfd):
    from executorch.exir._serialize._program import deserialize_pte_binary

    path = os.environ.get("HAILO_TEST_CLASSIFIER")
    if not path:
        pytest.skip("Set HAILO_TEST_CLASSIFIER")
    data = bytearray(Path(path).read_bytes())
    file = deserialize_pte_binary(bytes(data))
    if corrupt == "hef":
        (hef,) = file.named_data.buffers
        index = data.index(bytes(hef))
        reason = "embedded HEF checksum mismatch"
    else:
        (blob,) = file.program.backend_delegate_data
        metadata = bytes(blob.data)
        index = data.index(metadata) + (4 if corrupt == "version" else len(metadata) - 1)
        reason = "invalid metadata"
    data[index] ^= 1
    program = runtime.load_program(bytes(data))
    with pytest.raises(RuntimeError):
        program.load_method("forward")
    assert f"HailoDelegate {reason}" in capfd.readouterr().err


@pytest.mark.native
def test_profile_scope(runtime):
    with profile() as counters, pytest.raises(RuntimeError, match="already active"), profile():
        pass
    assert counters["calls"] == counters["frames"] == 0
    with pytest.raises(ValueError), profile():
        raise ValueError("inference failed")
    with profile() as stats:
        pass
    assert stats == counters


def _check_transfer(outputs, references, direct, index):
    if direct:
        torch.testing.assert_close(outputs, references[index], rtol=0, atol=0)
    else:
        # A stale binding must not be able to pass on repeated identical data.
        for previous in references:
            assert any(not torch.equal(a, b) for a, b in zip(previous, outputs, strict=True))
        references.append([v.clone() for v in outputs])


@pytest.mark.hardware
def test_direct_io(runtime, tmp_path):
    import mmap

    from executorch.exir._serialize._program import deserialize_pte_binary

    from executorch_hailo.lowering import Hef, Stream, from_hef, inspect_pte

    path = os.environ.get("HAILO_TEST_CLASSIFIER")
    if not path:
        pytest.skip("Set HAILO_TEST_CLASSIFIER to a 224x224 classifier")
    inputs = torch.randn(3, 1, 224, 224, 3, generator=torch.Generator().manual_seed(42))
    if inputs[0].nbytes % mmap.PAGESIZE:
        pytest.skip("224x224 RGB float32 frames do not span whole pages on this host")
    info = inspect_pte(path, verbose=True)[0]
    file = deserialize_pte_binary(Path(path).read_bytes())
    entry = file.named_data.pte_data["hailo.hef." + info["sha256"]]
    hef = tmp_path / "model.hef"
    hef.write_bytes(file.named_data.buffers[entry.buffer_index])
    net = Hef(hef, (1, 3, 224, 224), (Stream(info["outputs"][0]["name"], (1, 1000)),))
    data = from_hef(net, input_layout="nhwc", page_size=mmap.PAGESIZE).buffer
    hef.unlink()
    references = []
    for direct in (0, 1):
        options = {"HailoDelegate": {"direct_io": direct}}
        program = runtime.load_program(data, backend_options=options)
        method = program.load_method("forward")
        for i, offset in enumerate((0, 4, 0)):
            x = inputs[i]
            buf = mmap.mmap(-1, x.nbytes + 4)
            view = torch.frombuffer(buf, dtype=x.dtype, offset=offset, count=x.numel()).view_as(x)
            view.copy_(x)
            with profile() as stats:
                (out,) = method.execute([view])
            _check_transfer([out], references, direct, i)
            assert stats["frames"] == stats["calls"] == 1
            assert stats["input_bytes"] == x.nbytes and stats["inference_ns"] > 0
            assert stats["output_bytes"] == out.nbytes
            eligible = direct and not offset
            assert stats["direct_input_bytes"] == (x.nbytes if eligible else 0)


@pytest.mark.hardware
def test_direct_outputs(runtime):
    import mmap

    from executorch.exir import ExecutorchBackendConfig, to_edge_transform_and_lower
    from executorch.exir.passes.memory_planning_pass import MemoryPlanningPass

    from executorch_hailo.lowering import HailoPartitioner, Hef, export_hef

    path = os.getenv("HAILO_TEST_DIRECT_HEF")
    python = os.getenv("HAILORT_PYTHON")
    if not path or not python:
        pytest.skip("Set HAILO_TEST_DIRECT_HEF and HAILORT_PYTHON for direct output tests")
    net = Hef.inspect(path, python=python)
    options = {"input_layout": "nhwc", "quantized": True}
    graph = export_hef(net, batch_size=3, **options)
    edge = to_edge_transform_and_lower(graph, partitioner=[HailoPartitioner(net, **options)])
    plan = MemoryPlanningPass(alloc_graph_input=False, alloc_graph_output=False)
    data = edge.to_executorch(config=ExecutorchBackendConfig(memory_planning_pass=plan)).buffer
    _, c, h, w = net.image
    inputs = torch.randint(
        256, (3, 3, h, w, c), dtype=torch.uint8, generator=torch.Generator().manual_seed(42)
    )
    references = []
    for direct in (0, 1):
        program = runtime.load_program(
            data, backend_options={"HailoDelegate": {"direct_io": direct}}
        )
        method = program.load_method("forward")
        meta = program.metadata("forward")
        for index, offset in enumerate((0, 1, 0)):
            buffers = []
            for i in range(meta.num_outputs()):
                shape = meta.output_tensor_meta(i).sizes()
                size = torch.Size(shape).numel()
                assert size // shape[0] % mmap.PAGESIZE == 0
                buf = mmap.mmap(-1, size + offset)
                output = torch.frombuffer(buf, dtype=torch.uint8, offset=offset).view(shape)
                buffers.append(output)
                method.set_output(output, i)
            with profile() as stats:
                method.execute([inputs[index]])
            _check_transfer(buffers, references, direct, index)
            expected = sum(t.nbytes for t in buffers) if direct and not offset else 0
            assert stats["direct_output_bytes"] == expected
