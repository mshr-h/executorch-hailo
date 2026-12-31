# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Static partitioning and calibration without a vendor SDK."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from executorch.exir import to_edge, to_edge_transform_and_lower
from executorch.exir.pass_base import ExportedProgramPassBase, ExportedProgramPassResult
from torch import nn

from executorch_hailo import compiler
from executorch_hailo.lowering import Build, HailoPartitioner, dry_run, inspect_pte, lower, rebatch


def graph():
    m = nn.Sequential(
        nn.Conv2d(3, 4, 1), nn.ReLU(), nn.Tanh(), nn.Conv2d(4, 2, 1), nn.ReLU(), nn.Tanh()
    ).eval()
    data = torch.linspace(-2, 2, 4 * 3 * 8 * 8).reshape(4, 3, 8, 8)
    return torch.export.export(m, (data[:1],)), m, data


def test_reasons_and_transfer_budget(monkeypatch):
    monkeypatch.delenv("HAILO_HEF_COMPILER", raising=False)
    ep, _, _ = graph()
    report = dry_run(ep, min_partition_ops=2)
    assert report["selected"] == 2
    assert [p["transfer_bytes"] for p in report["partitions"]] == [7 * 8 * 8 * 4, 6 * 8 * 8 * 4]
    cpu = [n for n in report["nodes"] if not n["partition"]]
    assert len(cpu) == 2 and all("tanh" in n["op"] and n["reason"] for n in cpu)
    limited = dry_run(ep, max_transfer_bytes=6 * 8 * 8 * 4)
    assert limited["selected"] == 1
    assert limited["partitions"][0]["reason"] == "above max_transfer_bytes"
    assert dry_run(ep, min_partition_ops=3)["selected"] == 0
    for n in (None, 0, -1, True, 1.5):
        with pytest.raises(ValueError):
            dry_run(ep, min_partition_ops=n)


def test_multiple_external_inputs():
    class Pair(nn.Module):
        def forward(self, x):
            return torch.tanh(x) + x

    ep = torch.export.export(Pair(), (torch.zeros(1, 3, 4, 4),))
    report = dry_run(ep)
    assert report["selected"] == 0
    assert "one activation" in report["partitions"][0]["reason"]


def test_unsupported_tuple_producer():
    pool = nn.MaxPool2d(2, return_indices=True)
    report = dry_run(torch.export.export(pool, (torch.zeros(1, 3, 8, 8),)))
    assert report["selected"] == 0
    assert all(n["reason"] for n in report["nodes"])


@pytest.mark.parametrize("mode", ["stale", "transform", "edge"])
def test_calibration_after_weight_replacement(tmp_path, monkeypatch, mode):
    class ReplaceBias(ExportedProgramPassBase):
        def call(self, ep):
            ep.state_dict["0.bias"] = nn.Parameter(torch.ones(3))
            return ExportedProgramPassResult(ep, True)

    model = nn.Sequential(nn.Conv2d(3, 3, 1), nn.Tanh(), nn.ReLU()).eval()
    nn.init.constant_(model[0].bias, -1)
    x = torch.zeros(1, 3, 4, 4)
    path = tmp_path / "calibration.npy"
    np.save(path, x.numpy())
    monkeypatch.setattr(
        compiler,
        "check_compiler",
        lambda *a, **kw: {"capabilities": {"min_calibration_samples": 1}},
    )
    monkeypatch.setattr(compiler, "compile_graph", lambda *args: (b"hef", ["out"]))
    root = tmp_path / "work"
    build = Build(path, root, compiler=tmp_path / "compiler", validation_samples=1)
    hp = HailoPartitioner(build, min_partition_ops=1)
    ep = torch.export.export(model, (x,))
    passes = [ReplaceBias(), hp.calibration_pass]
    if mode == "stale":
        with pytest.raises(ValueError, match="calibration_pass"):
            to_edge_transform_and_lower(ep, transform_passes=[ReplaceBias()], partitioner=[hp])
        assert not (root / "activation_0.npy").exists()
        return
    if mode == "transform":
        to_edge_transform_and_lower(ep, transform_passes=passes, partitioner=[hp])
    else:
        to_edge(ep).transform(passes).to_backend(hp)
    actual = torch.from_numpy(np.load(root / "activation_0.npy"))
    torch.testing.assert_close(actual, torch.ones_like(x).tanh())


@pytest.mark.parametrize("missing_manifest", [False, True])
def test_multiple_partitions(tmp_path, monkeypatch, missing_manifest):
    ep, model, data = graph()
    src = tmp_path / "data.npy"
    np.save(src, data.numpy())
    root = tmp_path / "model"
    opts = Build(src, root, compiler=tmp_path / "compiler")
    monkeypatch.setattr(
        compiler,
        "check_compiler",
        lambda *a, **kw: {"capabilities": {"min_calibration_samples": 4}},
    )
    expected = [data, model[:3](data).detach()]
    calls = []

    def compile_graph(module, request, shape):
        activations = torch.from_numpy(np.load(request["calibration"]))
        torch.testing.assert_close(activations, expected[len(calls)])
        assert tuple(activations[:1].shape) == shape
        d = Path(request["directory"])
        d.mkdir()
        if not missing_manifest or d.name != "hailo_1":
            (d / "manifest.json").write_text("{}")
        calls.append(d.name)
        return d.name.encode(), ["net/output"]

    monkeypatch.setattr(compiler, "compile_graph", compile_graph)
    if missing_manifest:
        with pytest.raises(FileNotFoundError, match="hailo_1/manifest.json"):
            lower(ep, opts, fallback="portable")
        assert not (root / "manifest.json").exists()
        return
    with pytest.raises(NotImplementedError, match="tanh"):
        lower(ep, opts)
    result = lower(ep, opts, fallback="xnnpack", min_partition_ops=2, page_size=4096)
    pte = root / "model.pte"
    pte.write_bytes(result.buffer)
    assert calls == ["hailo_0", "hailo_1"]
    assert str(tmp_path).encode() not in result.buffer
    assert json.loads((root / "plan.json").read_text())["selected"] == 2
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["backends"] == ["HailoDelegate", "XnnpackBackend"] * 2
    assert manifest["pte_sha256"] == hashlib.sha256(result.buffer).hexdigest()
    assert [part["delegate_index"] for part in inspect_pte(pte)] == [0, 2]
    with pytest.raises(ValueError, match="single"):
        rebatch(pte, batch_size=2)
    with pytest.raises(FileExistsError):
        lower(ep, opts, fallback="portable")


@pytest.mark.parametrize("fallback", ["portable", "xnnpack"])
def test_cpu_only_by_policy(tmp_path, monkeypatch, fallback):
    from executorch.runtime import Runtime

    monkeypatch.delenv("HAILO_HEF_COMPILER", raising=False)
    ep, model, data = graph()
    opts = Build(tmp_path / "missing.npy", tmp_path / "out")
    result = lower(ep, opts, fallback=fallback, max_transfer_bytes=1)
    assert json.loads((opts.directory / "plan.json").read_text())["selected"] == 0
    backends = json.loads((opts.directory / "manifest.json").read_text())["backends"]
    assert set(backends) == ({"XnnpackBackend"} if fallback == "xnnpack" else set())
    program = Runtime.get().load_program(result.buffer)
    (actual,) = program.load_method("forward").execute([data[:1]])
    torch.testing.assert_close(actual, model(data[:1]))


def test_view_only_stays_on_cpu(tmp_path):
    class Views(nn.Module):
        def forward(self, x):
            return x.reshape(1, 3, 4, 16).reshape(1, 3, 8, 8)

    ep = torch.export.export(Views(), (torch.rand(1, 3, 8, 8),))
    plan = dry_run(ep)
    assert not plan["selected"] and "view-only" in plan["partitions"][0]["reason"]
    result = lower(ep, Build(tmp_path / "unused.npy", tmp_path / "out"), fallback="portable")
    assert not result.executorch_program.execution_plan[0].delegates


def test_channels_last_rejected_before_compilation(tmp_path):
    model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU()).eval()
    x = torch.rand(1, 3, 16, 16).contiguous(memory_format=torch.channels_last)
    ep = torch.export.export(model, (x,))
    opts = Build(tmp_path / "unused.npy", tmp_path / "out")
    with pytest.raises(ValueError, match="contiguous"):
        dry_run(ep)
    for fallback in (None, "portable"):
        with pytest.raises(ValueError, match="contiguous"):
            lower(ep, opts, fallback=fallback)
    assert not opts.directory.exists()


def test_noncontiguous_region_output(tmp_path):
    model = nn.Conv2d(3, 8, 3).to(memory_format=torch.channels_last).eval()
    ep = torch.export.export(model, (torch.rand(1, 3, 12, 16),))
    plan = dry_run(ep)
    assert not plan["selected"] and "contiguous" in plan["partitions"][0]["reason"]
    opts = Build(tmp_path / "unused.npy", tmp_path / "out", compiler=tmp_path / "unused")
    with pytest.raises(ValueError, match="contiguous"):
        lower(ep, opts)
    assert not opts.directory.exists()


@pytest.mark.parametrize("shape", [(1, 4), (2, 3, 4, 4)])
def test_consistent_input_contract(tmp_path, shape):
    ep = torch.export.export(nn.ReLU(), (torch.zeros(shape),))
    opts = Build(tmp_path / "missing.npy", tmp_path / "out")
    with pytest.raises(ValueError, match="NCHW"):
        dry_run(ep)
    with pytest.raises(ValueError, match="NCHW"):
        lower(ep, opts, fallback="portable", max_transfer_bytes=1)
    assert not opts.directory.exists()


def test_explicit_fallback(tmp_path):
    ep, _, _ = graph()
    opts = Build(tmp_path / "missing.npy", tmp_path / "out")
    with pytest.raises(ValueError, match="fallback"):
        lower(ep, opts, min_partition_ops=2)
    with pytest.raises(ValueError, match="fallback"):
        lower(ep, opts, fallback="unknown")
    assert not opts.directory.exists()


@pytest.mark.parametrize("fallback", ["portable", "xnnpack"])
@pytest.mark.parametrize("cpu_input", [False, True])
def test_constant_output_stays_on_cpu(tmp_path, fallback, cpu_input):
    from executorch.runtime import Runtime

    class Branch(nn.Module):
        def forward(self, x):
            if cpu_input:
                return x.tanh(), self.p.tanh().relu()
            bias = self.p.relu()
            return x + bias, bias

    model = Branch()
    x = torch.randn(1, 3, 4, 4)
    model.register_buffer("p", torch.randn_like(x))
    ep = torch.export.export(model, (x,))
    plan = dry_run(ep)
    assert not plan["selected"] and "depend on" in plan["partitions"][0]["reason"]
    opts = Build(tmp_path / "unused.npy", tmp_path / "out", compiler=tmp_path / "unused")
    result = lower(ep, opts, fallback=fallback)
    assert json.loads((opts.directory / "plan.json").read_text()) == plan
    program = Runtime.get().load_program(result.buffer)
    actual = program.load_method("forward").execute([x])
    torch.testing.assert_close(tuple(actual), model(x))
