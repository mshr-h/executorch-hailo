# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

import hashlib
import json
import operator
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from executorch.exir import to_edge_transform_and_lower
from executorch.exir.pass_base import PassResult
from executorch.exir.schema import DelegateCall

from executorch_hailo import compiler, lowering
from executorch_hailo._metadata import Metadata, Port
from executorch_hailo.compiler import Build
from executorch_hailo.lowering import FcrHef, Hef, Nms, Stream, from_hef, lower, rebatch

IMAGE = (1, 3, 16, 16)
FC = Stream("network/dense1", (1, 4))
CONV = Stream("network/conv7", (1, 8, 8, 8))


def metadata(p, d):
    assert not d.compile_specs
    return Metadata.decode(
        bytes(p.executorch_program.backend_delegate_data[d.processed.index].data)
    )


def check_plan(p, raw, path, expected, args):
    (plan,) = p.executorch_program.execution_plan
    (d,) = plan.delegates
    assert d.id == "HailoDelegate"
    meta = metadata(p, d)
    assert meta.inputs == (Port("nchw", IMAGE),)
    assert [(p.layout, p.name.encode()) for p in meta.outputs if p.layout != "count"] == expected
    assert meta.batch == 1 and meta.digest == hashlib.sha256(raw).digest()
    assert not plan.operators
    assert plan.values[plan.inputs[0]].val.allocation_info is None
    (inst,) = plan.chains[0].instructions
    call = inst.instr_args
    assert isinstance(call, DelegateCall)
    assert len(call.args) == args
    assert len(call.scratch) == 1 + len(expected)
    assert all(x.size >= 65536 for x in call.scratch)
    key = b"hailo.hef." + hashlib.sha256(raw).hexdigest().encode()
    assert key in p.buffer
    assert p.buffer.count(raw) == 1
    assert str(path).encode() not in p.buffer


@pytest.mark.parametrize(
    ("outputs", "expected", "args"),
    [
        ((FC,), [("nc", b"network/dense1")], 2),
        ((CONV, FC), [("nchw", b"network/conv7"), ("nc", b"network/dense1")], 3),
        ((FC, CONV), [("nc", b"network/dense1"), ("nchw", b"network/conv7")], 3),
        (Nms(80, 300), [("nms", b"")], 3),
    ],
)
def test_binary_program(tmp_path, outputs, expected, args):
    raw = b"fixture-binary-for-serialization"
    f = tmp_path / "input.hef"
    f.write_bytes(raw)
    p = from_hef(Hef(f, IMAGE, outputs))
    f.unlink()
    check_plan(p, raw, tmp_path, expected, args)


@pytest.mark.parametrize(
    "exported,requested,reason",
    [
        ((FC,), (CONV,), "output 0 shape"),
        ((FC,), (FC, CONV), "output count"),
        (Nms(80, 100), Nms(80, 300), "output 0 shape"),
        (Nms(80, 100), Nms(20, 100), "ports differ"),
        ((FC, Stream("other", FC.shape)), (Stream("other", FC.shape), FC), "ports differ"),
    ],
)
def test_hef_contract_before_packing(tmp_path, exported, requested, reason):
    path = tmp_path / "unread.hef"
    graph = lowering.export_hef(Hef(path, IMAGE, exported))
    partitioner = lowering.HailoPartitioner(Hef(path, IMAGE, requested))
    with pytest.raises(ValueError, match=reason):
        to_edge_transform_and_lower(graph, partitioner=[partitioner])


@pytest.mark.parametrize(
    "shape", [(3, 16, 16), (2, 3, 16, 16), (1, -2, 16, 16), (1, 3, 0, 16), (1, 3, 1 << 24, 16)]
)
def test_bad_image(shape):
    with pytest.raises(ValueError):
        Hef(Path("x"), shape, (FC,))


@pytest.mark.parametrize(
    "name,shape",
    [
        ("", (1, 8)),
        ("x" * 128, (1, 2)),
        ("s\0", (1, 2)),
        ("x", (1,)),
        ("x", (1, 1, 1)),
        ("x", (1, 0)),
    ],
)
def test_bad_stream(name, shape):
    with pytest.raises(ValueError):
        Stream(name, shape)


@pytest.mark.parametrize("out", [(), (FC, FC)])
def test_ambiguous(out):
    with pytest.raises(ValueError):
        Hef(Path("x"), IMAGE, out)


@pytest.mark.parametrize("classes,limit", [(0, 300), (1, 0), (80, 8192), (False, 1)])
def test_bad_nms(classes, limit):
    with pytest.raises(ValueError):
        Nms(classes, limit)


def test_missing_and_empty_hef(tmp_path):
    net = Hef(tmp_path / "new.hef", IMAGE, (FC,))
    with pytest.raises(FileNotFoundError):
        from_hef(net)
    net.path.touch()
    with pytest.raises(ValueError, match="Empty HEF"):
        from_hef(net)


def test_missing_sdk(tmp_path, monkeypatch):
    monkeypatch.delenv("HAILO_HEF_COMPILER", raising=False)
    with pytest.raises(ValueError, match="HAILO_HEF_COMPILER"):
        Build(tmp_path, tmp_path).request()
    monkeypatch.setenv("HAILO_HEF_COMPILER", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="Compiler executable"):
        compiler.invoke(Build(tmp_path, tmp_path).request())


def test_invalid_calibration_file(tmp_path):
    path = tmp_path / "input.npy"
    for data in (b"", b"PK\x03\x04", b"\x93NUMPY\x01\x00"):
        path.write_bytes(data)
        with pytest.raises(ValueError, match="calibration .npy"):
            compiler.check_dataset(path, IMAGE)


@pytest.mark.parametrize("kind", ["nan", "empty", "short", "wrong-shape", "int", "ok"])
def test_calibration(tmp_path, kind):
    path = tmp_path / "input.npy"
    data = np.ones((1024, 3, 3, 2), np.float32)
    if kind == "nan":
        data[-1, 2, 2, 1] = np.nan
    elif kind == "empty":
        data = data[:0]
    elif kind == "short":
        data = data[:100]
    elif kind == "wrong-shape":
        data = data.transpose(0, 2, 3, 1)
    elif kind == "int":
        data = data.astype(np.uint8)
    np.save(path, data)
    if kind == "ok":
        samples = compiler.check_dataset(path, (1, 3, 3, 2))
        assert isinstance(samples, np.memmap) and samples.mode == "r"
        assert samples.shape == data.shape
    else:
        with pytest.raises(ValueError):
            compiler.check_dataset(path, (1, 3, 3, 2))


def test_unsupported(tmp_path):
    p = torch.export.export(torch.nn.Softmax(dim=1), (torch.rand(IMAGE),))
    with pytest.raises(NotImplementedError, match="softmax"):
        lower(p, Build(tmp_path, tmp_path, Path(sys.executable)))


@pytest.mark.parametrize("extra", ["scalar", "buffer", "folded", "input", "duplicate"])
def test_whole_graph_outputs_must_be_delegated(tmp_path, extra):
    class Mixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("constant", torch.ones(1, 3))

        def forward(self, x):
            y = x.relu()
            if extra == "folded":
                return y, self.constant.relu()
            return y, {"scalar": 0, "buffer": self.constant, "input": x, "duplicate": y}[extra]

    graph = torch.export.export(Mixed(), (torch.rand(IMAGE),))
    build = Build(tmp_path / "unused.npy", tmp_path / "out")
    with pytest.raises(ValueError, match="distinct computed tensor outputs"):
        lower(graph, build)
    assert not build.directory.exists()


def test_real_weights_and_clean_pte(tmp_path, monkeypatch):
    net = torch.nn.Conv2d(3, 8, 3, stride=2, padding=1).eval()
    x = torch.rand(IMAGE)
    p = torch.export.export(net, (x,))

    def build(module, request, shape):
        assert shape == IMAGE
        assert request["calibration"] == str(tmp_path)
        (y,) = torch.utils._pytree.tree_leaves(module(x))
        torch.testing.assert_close(y, net(x))
        (tmp_path / "manifest.json").write_text("{}")
        return b"weights-serialized-here", [CONV.name]

    monkeypatch.setattr(compiler, "compile_graph", build)
    result = lower(p, Build(tmp_path, tmp_path, Path(sys.executable)))
    check_plan(result, b"weights-serialized-here", tmp_path, [("nchw", CONV.name.encode())], 2)
    torch.testing.assert_close(net(x), p.module()(x))
    path = tmp_path / "single.pte"
    path.write_bytes(result.buffer)
    (plan,) = result.executorch_program.execution_plan
    (updated,) = rebatch(path, batch_size=2).executorch_program.execution_plan
    assert updated.container_meta_type == plan.container_meta_type


def test_onnx_path(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, stride=2, padding=1), torch.nn.ReLU()).eval()
    p = torch.export.export(net, (torch.rand(IMAGE),))
    path = tmp_path / "data.npy"
    np.save(path, np.ones((1024, 3, 16, 16), np.float32))

    tool = tmp_path / "adapter"
    tool.write_text(
        f"#!{sys.executable}\n"
        + """
import hashlib, json, sys
from pathlib import Path

if sys.argv[1] == "--check":
    print(json.dumps(dict(version=2, capabilities=dict(input=dict(dtype="float32", layout="nchw", batch=1), min_calibration_samples=1024, output_layouts=["nchw"], settings={}), adapter="test", adapter_version="1",
                          compiler_version="1", target="hailo8l")))
else:
    spec = json.loads(Path(sys.argv[1]).read_text())
    assert spec["outputs"] == ["out0"] and Path(spec["onnx"]).is_file()
    data = b"onnx-checked"
    Path("network.hef").write_bytes(data)
    result = dict(version=2, tensors=spec["tensors"], sha256=hashlib.sha256(data).hexdigest(),
                  outputs={"out0": "network/conv7"})
    Path("streams.json").write_text(json.dumps(result))
"""
    )
    tool.chmod(0o700)
    result = lower(p, Build(path, tmp_path / "out", tool))
    check_plan(result, b"onnx-checked", tmp_path, [("nchw", CONV.name.encode())], 2)
    assert (tmp_path / "out").stat().st_mode & 0o077 == 0
    checks = json.loads((tmp_path / "out/validation.json").read_text())
    assert len(checks) == 4 and all(c["onnx_max_abs"] < 1e-4 for c in checks)
    assert all(c["aten_max_abs"] < 1e-4 for c in checks)


@pytest.mark.parametrize(
    "image", [torch.zeros(2, 3, 16, 16), torch.zeros(IMAGE, dtype=torch.float64), torch.zeros(1, 3)]
)
def test_bad_graph_input(tmp_path, image):
    p = torch.export.export(torch.nn.ReLU(), (image,))
    with pytest.raises(ValueError, match="batch 1|float32|NCHW"):
        lower(p, Build(tmp_path, tmp_path, Path(sys.executable)))


@pytest.mark.parametrize("batch", [0, -1, 64, True, 0.5])
def test_invalid_batch(tmp_path, batch):
    with pytest.raises(ValueError, match="batch_size"):
        from_hef(Hef(tmp_path / "missing.hef", IMAGE, (FC,)), batch_size=batch)


@pytest.mark.parametrize("batch", [2, 3, 63])
@pytest.mark.parametrize("detection", [False, True])
def test_batched_contract(tmp_path, batch, detection):
    from executorch.exir.scalar_type import ScalarType

    path = tmp_path / "net.hef"
    raw = b"batched-network-fixture"
    path.write_bytes(raw)
    outputs = Nms(80, 300) if detection else (CONV, FC)
    p = from_hef(Hef(path, IMAGE, outputs), batch_size=batch)
    (plan,) = p.executorch_program.execution_plan
    (d,) = plan.delegates
    assert not plan.operators
    assert d.id == "HailoDelegate" and p.buffer.count(raw) == 1
    meta = metadata(p, d)
    assert meta.batch == batch
    if detection:
        assert meta.outputs == (Port("nms", (batch, 300, 6), classes=80), Port("count", (batch,)))
    assert plan.values[plan.inputs[0]].val.sizes == [batch, *IMAGE[1:]]
    assert plan.values[plan.inputs[0]].val.allocation_info is None
    assert [plan.values[o].val.sizes for o in plan.outputs] == (
        [[batch, 300, 6], [batch]] if detection else [[batch, 8, 8, 8], [batch, 4]]
    )
    if detection:
        assert plan.values[plan.outputs[1]].val.scalar_type == ScalarType.LONG
    (inst,) = plan.chains[0].instructions
    assert isinstance(inst.instr_args, DelegateCall)
    pages = [1, 8] if detection else [1, 1, 1]
    assert [x.size for x in inst.instr_args.scratch] == [(n * batch + 1) * 65536 for n in pages]


def test_rebatch_keeps_stream_order(tmp_path):
    path = tmp_path / "net.hef"
    raw = b"bin-for-rebatch"
    path.write_bytes(raw)
    file = tmp_path / "model.pte"
    file.write_bytes(from_hef(Hef(path, IMAGE, (FC, CONV)), batch_size=3).buffer)
    path.unlink()
    result = lowering.rebatch(file, batch_size=1)
    check_plan(result, raw, tmp_path, [("nc", FC.name.encode()), ("nchw", CONV.name.encode())], 3)
    file.write_bytes(file.read_bytes().replace(raw, b"!" * len(raw)))
    with pytest.raises(ValueError, match="checksum"):
        lowering.rebatch(file, batch_size=2)


def test_rebatch_in_method_order(tmp_path, monkeypatch):
    class Multi(torch.nn.Module):
        def forward(self, x):
            y = x.relu()
            return y.mean((2, 3)), y

    def compile_graph(module, request, shape):
        (tmp_path / "manifest.json").write_text("{}")
        return b"two streams", ["features", "pool"]

    monkeypatch.setattr(compiler, "compile_graph", compile_graph)
    graph = torch.export.export(Multi(), (torch.randn(IMAGE),))
    program = lower(graph, Build(tmp_path, tmp_path, Path(sys.executable)))
    path = tmp_path / "multi.pte"
    path.write_bytes(program.buffer)
    result = rebatch(path, batch_size=3)
    (plan,) = result.executorch_program.execution_plan
    outputs = metadata(result, plan.delegates[0]).outputs
    assert [(p.name, p.shape) for p in outputs] == [("pool", (3, 3)), ("features", (3, 3, 16, 16))]


def multi_input(path):
    inputs = (Stream("left", (1, 2, 3, 4)), Stream("right", (1, 2, 3, 4)))
    outputs = (Stream("first", (1, 1, 2, 3)), Stream("second", (1, 1, 2, 4)))
    return FcrHef(path, inputs, outputs)


def _reverse_projections(gm):
    a, b = [n for n in gm.graph.nodes if n.target is operator.getitem]
    a.prepend(b)
    return PassResult(gm, True)


def test_nms_projection_order(tmp_path):
    net = Hef(tmp_path / "nms.hef", IMAGE, Nms(2, 4))
    net.path.write_bytes(b"nms")
    with pytest.raises(ValueError, match="NMS.*detections before the count"):
        to_edge_transform_and_lower(
            lowering.export_hef(net),
            transform_passes=[_reverse_projections],
            partitioner=[lowering.HailoPartitioner(net)],
        )


def test_same_shape_wiring(tmp_path):
    # Keep the declarations unchanged while permuting both sides of the marker.
    net = multi_input(tmp_path / "ports.hef")
    net = FcrHef(net.path, net.inputs, tuple(Stream(s.name, IMAGE) for s in net.outputs))
    net.path.write_bytes(b"two-inputs-two-outputs")
    call = lowering.export_hef(net).module()

    class Reversed(torch.nn.Module):
        def forward(self, pair):
            first, second = call(pair["y"], pair["x"])
            return {"a": first, "b": second}

    pair = {name: torch.zeros(net.inputs[0].shape) for name in ("x", "y")}
    program = to_edge_transform_and_lower(
        torch.export.export(Reversed(), (pair,)),
        transform_passes=[_reverse_projections],
        partitioner=[lowering.HailoPartitioner(net)],
    ).to_executorch()
    (plan,) = program.executorch_program.execution_plan
    meta = metadata(program, plan.delegates[0])
    args = plan.chains[0].instructions[0].instr_args.args
    names = dict(zip(args, (p.name for p in meta.inputs + meta.outputs), strict=True))
    assert [names[i] for i in plan.inputs] == ["right", "left"]
    assert [names[i] for i in plan.outputs] == ["first", "second"]
    path = tmp_path / "model.pte"
    path.write_bytes(program.buffer)
    repacked = rebatch(path, batch_size=2)
    (new,) = repacked.executorch_program.execution_plan
    assert new.container_meta_type == plan.container_meta_type
    updated = metadata(repacked, new.delegates[0])
    assert [p.name for p in updated.inputs + updated.outputs] == [
        "right",
        "left",
        "first",
        "second",
    ]


def test_named_multi_input_fcr(tmp_path):
    path = tmp_path / "fusion.hef"
    path.write_bytes(b"mock-fcr")
    fusion = multi_input(path)
    program = from_hef(fusion)
    pte = tmp_path / "fusion.pte"
    pte.write_bytes(program.buffer)
    path.unlink()
    for batch, result in [(1, program), (2, rebatch(pte, batch_size=2))]:
        (plan,) = result.executorch_program.execution_plan
        (delegate,) = plan.delegates
        assert delegate.id == "HailoDelegate"
        meta = metadata(result, delegate)
        assert meta.batch == batch and len(meta.inputs) == len(meta.outputs) == 2
        assert all(p.layout == "fcr" for p in meta.inputs + meta.outputs)
        assert [s.name for s in meta.inputs + meta.outputs] == [
            p.name for p in (*fusion.inputs, *fusion.outputs)
        ]
        (instruction,) = plan.chains[0].instructions
        call = instruction.instr_args
        assert isinstance(call, DelegateCall)
        assert call.args == [*plan.inputs, *plan.outputs]
        assert len(call.scratch) == 4
        assert len(plan.inputs) == 2
        for i in plan.inputs:
            assert plan.values[i].val.allocation_info is None
        for i, stream in zip(call.args, (*fusion.inputs, *fusion.outputs), strict=True):
            assert plan.values[i].val.sizes == [batch, *stream.shape[1:]]
        assert result.buffer.count(b"mock-fcr") == 1


def test_fcr_invalid(tmp_path):
    multi = multi_input(tmp_path)
    swapped = FcrHef(tmp_path, multi.inputs[::-1], multi.outputs)
    with pytest.raises(ValueError, match="ports differ"):
        lower(lowering.export_hef(multi), swapped)
    swapped = FcrHef(tmp_path, multi.inputs, multi.outputs[::-1])
    with pytest.raises(ValueError, match="output 0 shape"):
        lower(lowering.export_hef(multi), swapped)
    with pytest.raises(ValueError, match="FCR"):
        FcrHef(tmp_path, multi.inputs, multi.inputs)
    with pytest.raises(ValueError, match="FCR"):
        FcrHef(tmp_path, (), multi.outputs)
    with pytest.raises(ValueError, match="FCR"):
        FcrHef(tmp_path, (Stream("flat", (1, 3)),), multi.outputs)


@pytest.mark.parametrize("bad", [0, False, 1025, 2.5])
def test_validation_count(bad, tmp_path):
    with pytest.raises(ValueError, match="validation_samples"):
        Build(tmp_path, tmp_path, tmp_path, validation_samples=bad).request()


@pytest.mark.parametrize("change", ["shape", "dtype", "nonfinite", "value"])
def test_conversion_check(change):
    x = np.ones((1, 2), np.float32)
    y = {"shape": x[0], "dtype": x.astype(np.float64), "nonfinite": x * np.inf, "value": x + 1}[
        change
    ]
    with pytest.raises(ValueError, match="ATen"):
        compiler._compare([x], [y], "ATen")


def test_export_compares_original_edge(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    model = torch.nn.Identity()
    monkeypatch.setattr(compiler, "_rewrite", lambda graph: torch.nn.ReLU())
    with pytest.raises(ValueError, match="differs from the original"):
        compiler.export_onnx(model, -np.ones(IMAGE, np.float32), tmp_path / "graph.onnx")
    assert not (tmp_path / "graph.onnx").exists()


def test_metadata_inspection(tmp_path, capsys, monkeypatch):
    from executorch_hailo.__main__ import main

    path = tmp_path / "net.hef"
    path.write_bytes(b"test-nms-data")
    file = tmp_path / "program.pte"
    file.write_bytes(from_hef(Hef(path, IMAGE, Nms(80, 100, "net/boxes"), "net/input")).buffer)
    path.unlink()
    monkeypatch.setattr(sys, "argv", ["executorch-hailo", "inspect", str(file)])
    main()
    output = capsys.readouterr().out
    assert str(tmp_path) not in output and "net/" not in output
    (info,) = json.loads(output)
    assert info["batch"] == 1 and info["inputs"][0]["shape"] == list(IMAGE)
    assert info["outputs"][1]["dtype"] == "int64" and info["outputs"][0]["classes"] == 80
    verbose = lowering.inspect_pte(file, verbose=True)[0]
    assert verbose["inputs"][0]["name"] == "net/input"
    assert verbose["outputs"][0]["name"] == "net/boxes"
    assert verbose["sha256"] == hashlib.sha256(b"test-nms-data").hexdigest()
    data = file.read_bytes()
    assert data.count(b"ETHL") == 1
    file.write_bytes(data.replace(b"ETHL", b"OLD!"))
    with pytest.raises(SystemExit):
        main()
    assert str(tmp_path) not in capsys.readouterr().err
    with pytest.raises(ValueError, match="Repack"):
        rebatch(file, batch_size=3)

    file.write_bytes(data[:4] + b"ET99" + data[8:])
    with pytest.raises(ValueError, match="PTE identifier"):
        lowering.inspect_pte(file)
    with pytest.raises(ValueError, match="PTE identifier"):
        rebatch(file, batch_size=3)


@pytest.mark.parametrize(
    "problem", ["missing", "scratch", "dtype", "shape", "order", "reference", "args"]
)
def test_inconsistent_call(tmp_path, monkeypatch, problem):
    from executorch.exir._serialize import _program
    from executorch.exir.scalar_type import ScalarType

    path = tmp_path / "model.hef"
    path.write_bytes(b"example")
    file = tmp_path / "model.pte"
    file.write_bytes(from_hef(Hef(path, IMAGE, (FC,))).buffer)
    parsed = _program.deserialize_pte_binary(file.read_bytes())
    plan = parsed.program.execution_plan[0]
    call = plan.chains[0].instructions[0].instr_args
    tensor = plan.values[call.args[0]].val
    if problem == "missing":
        plan.chains[0].instructions.clear()
    elif problem == "scratch":
        call.scratch[0].size += 1
    elif problem == "dtype":
        tensor.scalar_type = ScalarType.BYTE
    elif problem == "order":
        tensor.dim_order = [0, 2, 3, 1]
    elif problem == "shape":
        tensor.sizes[1] += 1
    elif problem == "reference":
        call.args[-1] = -1
    else:
        call.args.pop()
    monkeypatch.setattr(_program, "deserialize_pte_binary", lambda _: parsed)
    with pytest.raises(ValueError, match="Missing|PTE"):
        lowering.inspect_pte(file)
    with pytest.raises(ValueError, match="single|PTE"):
        rebatch(file, batch_size=2)


def test_metadata_corruption():
    meta = Metadata(bytes(32), 1, (Port("nchw", IMAGE),), (Port("nc", (1, 100), "out"),))
    data = meta.encode()
    assert Metadata.decode(data) == meta
    assert data[4] == 2 and data[41] == 16
    old = data[:4] + bytes([1]) + data[5:41] + data[42:-32]
    with pytest.raises(ValueError, match="Repack"):
        Metadata.decode(old + hashlib.sha256(old).digest())
    for i in range(len(data)):
        with pytest.raises(ValueError):
            Metadata.decode(data[:i])
        with pytest.raises(ValueError):
            Metadata.decode(data[:i] + bytes([data[i] ^ 1]) + data[i + 1 :])
    for index in (5, 6, 7, 8, 41, 42, 43, 44, 45, 46, 48, 64, 65, 66, 67, 68, 70, 78):
        body = bytearray(data[:-32])
        body[index] = 255
        with pytest.raises(ValueError):
            Metadata.decode(bytes(body) + hashlib.sha256(body).digest())


@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize("page", [4096, 16384, 65536])
def test_nhwc_rebatch_and_page_plan(tmp_path, raw, page):
    hef = tmp_path / "model.hef"
    hef.write_bytes(b"rgb")
    model = Hef(hef, IMAGE, (Stream("net/feature", (1, 7, 5, 3)), FC))
    pte = tmp_path / "model.pte"
    program = from_hef(model, input_layout="nhwc", quantized=raw, page_size=page)
    pte.write_bytes(program.buffer)
    (info,) = lowering.inspect_pte(pte)
    assert info["version"] == 2 and info["page_size"] == page
    call = program.executorch_program.execution_plan[0].chains[0].instructions[0].instr_args
    assert sum(s.size for s in call.scratch) == info["scratch_bytes"]
    hef.unlink()
    pte.write_bytes(rebatch(pte, batch_size=3).buffer)
    (info,) = lowering.inspect_pte(pte)
    assert info["page_size"] == page
    assert info["inputs"][0]["shape"] == (3, 16, 16, 3)
    assert info["outputs"][0]["shape"] == ((3, 5, 3, 7) if raw else (3, 7, 5, 3))
    assert info["outputs"][1]["shape"] == (3, 4)
    assert {p["dtype"] for p in info["inputs"] + info["outputs"]} == {"uint8" if raw else "float32"}


def test_invalid_packing_options(tmp_path):
    path = tmp_path / "file.hef"
    path.write_bytes(b"example")
    model = Hef(path, IMAGE, (FC,))
    with pytest.raises(ValueError, match="NHWC"):
        from_hef(model, quantized=True)
    with pytest.raises(ValueError, match="Raw"):
        from_hef(Hef(path, IMAGE, Nms(1, 5)), input_layout="nhwc", quantized=True)
    for page in (True, 512, 8192, 4096.0):
        with pytest.raises(ValueError, match="page_size"):
            from_hef(model, page_size=page)


def test_onnx_debug_paths_do_not_affect_cache():
    onnx = pytest.importorskip("onnx")

    def graph(path, weight):
        node = onnx.helper.make_node("Mul", ["image", "scale"], ["out0"])
        node.metadata_props.add(key="pkg.torch.onnx.stack_trace", value=path)
        node.metadata_props.add(key="namespace", value="network")
        tensor = onnx.helper.make_tensor("scale", onnx.TensorProto.FLOAT, [], [weight])
        model = onnx.helper.make_model(onnx.helper.make_graph([node], "test", [], [], [tensor]))
        compiler._strip_stack_traces(model)
        assert [(p.key, p.value) for p in model.graph.node[0].metadata_props] == [
            ("namespace", "network")
        ]
        return model.SerializeToString()

    assert graph("first", 2.0) == graph("second", 2.0)
    assert graph("first", 2.0) != graph("first", 3.0)
