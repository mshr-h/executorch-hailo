# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""The CLI works with caller-provided arrays and preserves method input order."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from executorch_hailo import runtime
from executorch_hailo.__main__ import main
from executorch_hailo._output import atomic_output


@pytest.mark.parametrize(
    "bad", ["dtype", "shape", "layout", "count", "timeout", "empty", "zip", None]
)
def test_multiple_inputs(tmp_path, monkeypatch, capsys, bad):
    source, other, output = (tmp_path / name for name in ["a.npy", "b.npy", "out.npz"])
    shape = (1, 2, 3, 4)
    x = np.arange(24, dtype=np.float32).reshape(shape)
    data = {"dtype": x.astype(np.float64), "shape": x[0], "layout": np.asfortranarray(x)}
    np.save(source, x)
    np.save(other, data.get(bad, x + 7))
    if bad in ("empty", "zip"):
        other.write_bytes(b"" if bad == "empty" else b"PK\x03\x04")
    args = ["executorch-hailo", "run", "model.pte", str(source), str(output.with_suffix(""))]
    if bad != "count":
        args += ["--input", str(other)]
    if bad == "timeout":
        args += ["--timeout-ms", "0"]
    monkeypatch.setattr(sys, "argv", args)

    def execute(inputs):
        assert bad is None
        a, b = inputs
        return a - b, torch.tensor([1])

    def load(path, *, backend_options):
        assert backend_options == {"HailoDelegate": {"timeout_ms": 10000}}
        meta = SimpleNamespace(
            num_inputs=lambda: 2,
            input_tensor_meta=lambda i: SimpleNamespace(
                sizes=lambda: shape, dtype_name=lambda: "float32"
            ),
        )
        return SimpleNamespace(
            method_names={"forward"},
            metadata=lambda name: meta,
            load_method=lambda name: SimpleNamespace(execute=execute),
        )

    monkeypatch.setattr(runtime, "register", lambda path: SimpleNamespace(load_program=load))
    if bad:
        with pytest.raises(SystemExit) as error:
            main()
        assert error.value.code == 2 and not output.exists()
        if bad in ("empty", "zip"):
            assert "Cannot read .npy input 1" in capsys.readouterr().err
    else:
        main()
        with np.load(output) as result:
            np.testing.assert_array_equal(result["arr_0"], np.full(shape, -7, dtype=np.float32))
            assert result["arr_1"].dtype == np.int64
            np.testing.assert_array_equal(result["arr_1"], [1])


@pytest.mark.parametrize("command", ["pack", "rebatch"])
def test_protect_hardlinked_input(tmp_path, monkeypatch, capsys, command):
    source = tmp_path / ("input.hef" if command == "pack" else "input.pte")
    source.write_bytes(b"original")
    output = tmp_path / "out.pte"
    output.hardlink_to(source)
    args = ["executorch-hailo", command, str(source), str(output), "--batch-size", "3"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and "separate PTE" in capsys.readouterr().err
    assert source.read_bytes() == b"original"


@pytest.mark.parametrize("index", [0, 1, 2])
def test_run_protects_all_inputs(tmp_path, monkeypatch, capsys, index):
    files = [tmp_path / name for name in ("model.pte", "image.npy", "extra.npy")]
    for path in files:
        path.write_bytes(b"original")
    dest = tmp_path / "out.npz"
    if index == 0:
        dest.symlink_to(files[index])
    else:
        dest.hardlink_to(files[index])
    argv = ["run", *files[:2], dest.with_suffix("") if index else dest, "--input", files[2]]
    monkeypatch.setattr(sys, "argv", ["executorch-hailo", *map(str, argv)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and "separate NPZ" in capsys.readouterr().err
    assert files[index].read_bytes() == b"original"


def test_failed_write_keeps_previous_output(tmp_path):
    dest = tmp_path / "output.pte"
    dest.write_bytes(b"previous")
    with pytest.raises(OSError, match="disk full"), atomic_output(dest) as file:
        file.write(b"partial")
        raise OSError("disk full")
    assert dest.read_bytes() == b"previous" and list(tmp_path.iterdir()) == [dest]


def test_pack_rejects_wrong_architecture(tmp_path, monkeypatch, capsys):
    cli = tmp_path / "hailortcli"
    cli.write_text("#!/bin/sh\necho 'Architecture HEF was compiled for: HAILO8'\n")
    cli.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    out = tmp_path / "bad.pte"
    monkeypatch.setattr(sys, "argv", ["executorch-hailo", "pack", "input.hef", str(out)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and "HAILO8L HEF, got HAILO8" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("wide", ["input", "output"])
def test_quantized_pack_requires_uint8_streams(monkeypatch, tmp_path, wide):
    from executorch_hailo import _streams
    from executorch_hailo.lowering import Hef, from_hef

    def stream(name):
        fmt = SimpleNamespace(order="NHWC", type="UINT16" if name == wide else "UINT8")
        return SimpleNamespace(name=name, shape=(3, 4, 5), format=fmt)

    network = SimpleNamespace(
        get_network_group_names=lambda: ["net"],
        get_input_vstream_infos=lambda: [stream("input")],
        get_output_vstream_infos=lambda: [stream("out0"), stream("output")],
    )
    sdk = SimpleNamespace(
        HEF=lambda _: network,
        FormatOrder=SimpleNamespace(NHWC="NHWC", FCR="FCR", NC="NC"),
        FormatType=SimpleNamespace(UINT8="UINT8"),
    )
    monkeypatch.setitem(sys.modules, "hailo_platform", sdk)
    path = tmp_path / "mixed.hef"
    path.write_bytes(b"mock-hef")
    model = Hef._from_description(path, _streams.inspect(path))
    with pytest.raises(ValueError, match="UINT8"):
        from_hef(model, input_layout="nhwc", quantized=True)
    assert from_hef(model).buffer


@pytest.mark.parametrize(
    "command,filename",
    [
        ("dry-run", "corrupt"),
        ("dry-run", "weights.pt"),
        ("dry-run", "data.npz"),
        ("rebatch", "corrupt"),
    ],
)
def test_invalid_archive(tmp_path, monkeypatch, capsys, command, filename):
    path = tmp_path / filename
    if filename == "weights.pt":
        torch.save({"weight": torch.ones(1)}, path)
    elif filename == "data.npz":
        np.savez(path, data=np.ones(1))
    else:
        path.write_bytes(b"bad\n")
    args = ["executorch-hailo", command, str(path)]
    if command == "rebatch":
        args.extend([str(tmp_path / "new.pte"), "--batch-size", "2"])
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        main()
    message = capsys.readouterr().err
    assert error.value.code == 2 and "error:" in message and "Traceback" not in message
    if command == "dry-run":
        assert "torch.export.save" in message and str(tmp_path) not in message


def test_dry_run(tmp_path, monkeypatch, capsys):
    import json

    monkeypatch.delenv("HAILO_HEF_COMPILER", raising=False)
    path = tmp_path / "graph.pt2"
    graph = torch.export.export(torch.nn.ReLU(), (torch.zeros(1, 3, 4, 4),))
    torch.export.save(graph, path)
    monkeypatch.setattr(
        sys, "argv", ["executorch-hailo", "dry-run", str(path), "--max-transfer-bytes", "1"]
    )
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["selected"] == 0
    assert report["partitions"][0]["reason"] == "above max_transfer_bytes"
    assert report["partitions"][0]["transfer_bytes"] == 384


def test_rebatch_nms_offline(tmp_path, monkeypatch):
    from executorch_hailo.lowering import Hef, Nms, from_hef, inspect_pte

    hef, src, dst = (tmp_path / name for name in ("net.hef", "in.pte", "out.pte"))
    hef.write_bytes(b"fake-hef-nms")
    src.write_bytes(from_hef(Hef(hef, (1, 3, 16, 16), Nms(80, 300))).buffer)
    hef.unlink()
    monkeypatch.setattr(Hef, "inspect", lambda *_a, **_kw: pytest.fail("No SDK required"))
    monkeypatch.setattr(
        sys, "argv", ["executorch-hailo", "rebatch", str(src), str(dst), "--batch-size", "4"]
    )
    main()
    (info,) = inspect_pte(dst)
    assert [(p["shape"], p["dtype"]) for p in info["outputs"]] == [
        ((4, 300, 6), "float32"),
        ((4,), "int64"),
    ]
