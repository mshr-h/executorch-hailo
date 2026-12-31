# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from executorch.exir.schema import DelegateCall, KernelCall

from examples.whisper.__main__ import main
from examples.whisper.assets import CHECKSUMS, sources
from examples.whisper.whisper import SAMPLE_RATE, VARIANTS, Whisper, read_wav
from examples.whisper.whisper_decoder import decoder_weights, quantize_rows
from examples.whisper.whisper_export import pack_whisper
from executorch_hailo.lowering import FcrHef, Hef, Stream


def test_weight_quantization():
    w = np.array([[0, 0, 0], [-1, 0, 1], [10, -3, -4]], dtype=np.float32)
    q, scale = quantize_rows(w)
    assert q.dtype == np.int8 and scale.dtype == np.float32
    assert q[1].tolist() == [-127, 0, 127]
    assert scale.shape == (3,) and (scale > 0).all()
    assert (np.abs(q * scale[:, None] - w) <= scale[:, None] * 0.501).all()


def test_asset_manifest():
    manifest = (Path(__file__).parents[1] / "ASSETS.md").read_text()
    names = set()
    for model, (seconds, _) in VARIANTS.items():
        cpu = dict(sources(model, encoder="cpu"))
        weights = f"{model}.safetensors"
        assert set(cpu) == {weights, "mel_filters.npz", "tokenizer.json"}
        assert f"whisper-{model}/" in cpu[weights]
        files = dict(sources(model))
        assert files.keys() - cpu.keys() == {f"whisper_{model}_{seconds}s_encoder.hef"}
        assert cpu.items() <= files.items()
        for name, url in files.items():
            assert f"[{name}]({url}) | `{CHECKSUMS[name]}`" in manifest
        names.update(files)
    assert names == CHECKSUMS.keys()


def test_invalid_encoder_checkpoint(tmp_path):
    from examples.whisper.whisper_encoder import load_encoder

    safetensors = pytest.importorskip("safetensors.torch")
    path = tmp_path / "tiny.safetensors"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Invalid Whisper encoder checkpoint"):
        load_encoder(path, 384, 1000)
    for bad in [torch.ones(1, 1), torch.full((384, 80, 3), float("nan"))]:
        safetensors.save_file({"model.encoder.conv1.weight": bad}, path)
        with pytest.raises(ValueError, match=r"Invalid encoder parameter conv1.weight"):
            load_encoder(path, 384, 1000)
    with pytest.raises(ValueError, match="encoder="):
        pack_whisper("tiny", tmp_path, encoder="bad")


def test_encoder_primitives():
    from torch.nn import functional as F

    from examples.whisper.whisper_encoder import _Attention, _Norm

    x = torch.randn(17, 128, generator=torch.Generator().manual_seed(42))
    norm = _Norm(128)
    torch.testing.assert_close(norm(x), F.layer_norm(x, (128,), norm.weight, norm.bias))
    attn = _Attention(128)
    q, k, v = [t.reshape(17, 2, 64).transpose(0, 1) for t in attn.qkv(x).chunk(3, dim=-1)]
    y = F.scaled_dot_product_attention(q, k, v)
    torch.testing.assert_close(attn(x), attn.out_proj(y.transpose(0, 1).reshape(17, 128)))


@pytest.mark.parametrize("model,frames,width", [("tiny", 1000, 384), ("base", 500, 512)])
@pytest.mark.parametrize("encoder", ["hailo", "cpu"])
def test_whisper_pte_structure(tmp_path, monkeypatch, model, frames, width, encoder):
    path = tmp_path / f"whisper_{model}_{frames // 100}s_encoder.hef"
    path.write_bytes(b"mock-encoder-hef")

    def inspect(file, *, python):
        assert encoder == "hailo"
        assert file == path
        return FcrHef(
            file,
            (Stream("enc/mel", (1, 1, frames, 80)),),
            (Stream("enc/out", (1, 1, frames // 2, width)),),
        )

    monkeypatch.setattr(Hef, "inspect", inspect)
    monkeypatch.setattr(
        "examples.whisper.whisper_export.vocabulary",
        lambda _: (
            torch.arange(2, dtype=torch.int32),
            torch.tensor([1], dtype=torch.uint8),
            torch.tensor([2], dtype=torch.uint8),
        ),
    )

    def weights(checkpoint, d):
        assert checkpoint.name == f"{model}.safetensors" and d == width
        return (
            torch.ones(1, d),
            torch.zeros(448, d),
            torch.zeros(16, dtype=torch.int8),
            torch.zeros(12),
        )

    monkeypatch.setattr("examples.whisper.whisper_decoder.decoder_weights", weights)
    np.savez(tmp_path / "mel_filters.npz", mel_80=np.ones((80, 201), dtype=np.float32))
    if encoder == "cpu":
        pytest.importorskip("executorch.backends.xnnpack", reason="Requires the full SDK")
        from examples.whisper.whisper_encoder import Encoder

        def encoder_weights(checkpoint, d, length):
            assert checkpoint == tmp_path / f"{model}.safetensors"
            assert (d, length) == (width, frames)
            # Exercise real XNNPACK lowering with one representative attention block.
            module = Encoder(d, length)
            module.layers = module.layers[:1]
            return module.eval().requires_grad_(False)

        monkeypatch.setattr("examples.whisper.whisper_encoder.load_encoder", encoder_weights)
        pte = pack_whisper(model, tmp_path, encoder="cpu")
    else:
        pte = pack_whisper(model, tmp_path)
    plans = {plan.name: plan for plan in pte.executorch_program.execution_plan}
    assert set(plans) == {"encoder", "text_decoder", "whisper_assets"}
    enc, dec = plans["encoder"], plans["text_decoder"]
    assert [d.id for d in enc.delegates] == [
        "HailoDelegate" if encoder == "hailo" else "XnnpackBackend"
    ]
    assert not dec.delegates and not plans["whisper_assets"].delegates
    assert [(op.name, op.overload) for op in dec.operators] == [("et_hailo::whisper_decode", "out")]
    assert len(enc.chains[0].instructions) == len(dec.chains[0].instructions) == 1
    assert isinstance(enc.chains[0].instructions[0].instr_args, DelegateCall)
    assert isinstance(dec.chains[0].instructions[0].instr_args, KernelCall)
    assert [dec.values[i].val.sizes for i in dec.inputs] == [[1, 1, frames // 2, width], [2]]
    assert all(dec.values[i].val.allocation_info is None for i in dec.inputs)
    assert dec.values[dec.outputs[0]].val.sizes == [447]
    assert pte.buffer.count(b"mock-encoder-hef") == int(encoder == "hailo")
    assert not enc.operators
    assert enc.values[enc.inputs[0]].val.sizes == [1, 1, frames, 80]
    assert enc.values[enc.inputs[0]].val.allocation_info is None
    assert enc.values[enc.outputs[0]].val.sizes == [1, 1, frames // 2, width]
    assert bytes(tmp_path) not in pte.buffer


def test_invalid_decoder_checkpoint(tmp_path):
    safetensors = pytest.importorskip("safetensors.numpy")
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(b"invalid checkpoint")
    with pytest.raises(ValueError, match="Invalid Whisper checkpoint"):
        decoder_weights(bad, 384)
    safetensors.save_file({"model.decoder.embed_tokens.weight": np.zeros((1, 1))}, bad)
    with pytest.raises(ValueError, match="Invalid decoder parameter"):
        decoder_weights(bad, 512)


@pytest.mark.native
def test_cpp_invalid_max_tokens(tmp_path):
    runner = os.getenv("HAILO_TEST_WHISPER_RUNNER")
    if not runner:
        pytest.skip("Set HAILO_TEST_WHISPER_RUNNER")
    for value in ("0", "445", "-1", ""):
        result = subprocess.run(
            [runner, "missing.pte", "missing.wav", "--max-tokens", value],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        message = "1..444" if value == "445" else "positive integer"
        assert result.returncode != 0 and message in result.stderr


@pytest.mark.parametrize("name", ["base", "tiny"])
@pytest.mark.parametrize(
    "models",
    [
        pytest.param("HAILO_TEST_WHISPER", marks=pytest.mark.hardware),
        pytest.param("HAILO_TEST_WHISPER_CPU", marks=pytest.mark.native),
    ],
)
def test_cpp_cached_transcription(tmp_path, name, models):
    settings = (models, "HAILO_TEST_WAV", "HAILO_TEST_WHISPER_RUNNER")
    if not all(os.getenv(s) for s in settings):
        pytest.skip("Set " + ", ".join(settings))
    directory, wav, runner = [Path(os.environ[s]).resolve() for s in settings]
    samples = read_wav(wav)
    assert samples.any(), "HAILO_TEST_WAV must contain speech"
    pte = directory / f"{name}.pte"
    env = {**os.environ, "PATH": "/nonexistent", "OMP_NUM_THREADS": "2"}

    def run(*args):
        return subprocess.check_output(
            [runner, pte, wav, "ja", *args], cwd=tmp_path, env=env, text=True
        )

    # Run C++ first. Only one process can own this Hailo device.
    actual = run().removesuffix("\n")
    assert run("--max-tokens", "444").removesuffix("\n") == actual
    result = json.loads(run("--json"))
    out = json.loads(run("--max-tokens", "1", "--json"))
    model = Whisper(pte)
    expected = "XnnpackBackend" if models == "HAILO_TEST_WHISPER_CPU" else "HailoDelegate"
    assert model.encoder_backend == expected
    assert model.samples == VARIANTS[name][0] * SAMPLE_RATE
    features = {}

    def trace(label, tensors):
        features[label] = tensors[0]

    text, ids = model.decode(samples, trace=trace)
    assert actual == text
    _, stop, steps = features["text_decoder"][:3].tolist()
    assert len(ids) >= 2 and stop != 1 and steps < model.max_tokens
    assert result["tokens"] == ids + ([50257] if stop == 0 else [])
    assert result["stops"] == [stop] and result["decisions"] == [steps]
    assert out == {"tokens": ids[:1], "stops": [1], "decisions": [1]}
    # Exercise the CPU method directly, including invalid controls.
    for control in ([50258, 96], [50259, 0], [50259, 445], [50358, 96]):
        with pytest.raises(RuntimeError):
            model.decoder.execute([features["encoder"], torch.tensor(control, dtype=torch.int32)])


@pytest.mark.native
def test_cpp_extensible_pcm(tmp_path):
    runner = os.getenv("HAILO_TEST_WHISPER_RUNNER")
    models = os.getenv("HAILO_TEST_WHISPER_CPU")
    if not runner or not models:
        pytest.skip("Set the Whisper runner and CPU models for WAV tests")
    wav = tmp_path / "extensible.wav"
    pcm = bytes.fromhex("0100000000001000800000aa00389b71")
    fmt = struct.pack("<HHIIHHHHI", 0xFFFE, 1, 16000, 32000, 2, 16, 22, 16, 4)
    samples = bytes(2 * 16000)
    cmd = [runner, Path(models) / "tiny.pte", wav, "ja", "--json"]
    for subtype in (pcm, pcm[:-1], b"\x03" + pcm[1:]):
        data = b"WAVEfmt " + struct.pack("<I", len(fmt + subtype)) + fmt + subtype
        data += b"data" + struct.pack("<I", len(samples)) + samples
        wav.write_bytes(b"RIFF" + struct.pack("<I", len(data)) + data)
        result = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if subtype == pcm:
            assert read_wav(wav).shape == (16000,)
            assert result.returncode == 0, result.stderr
            assert json.loads(result.stdout) == {"tokens": [], "stops": [], "decisions": []}
        else:
            with pytest.raises(ValueError, match="PCM16"):
                read_wav(wav)
            assert result.returncode != 0 and "Expected PCM16" in result.stderr


def test_corrupt_asset_not_reused(tmp_path):
    from examples.whisper.assets import fetch

    path = tmp_path / "tiny.safetensors"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="SHA256"):
        fetch("tiny", tmp_path, encoder="cpu")
    assert path.read_bytes() == b"not a checkpoint"


def test_pack_protects_linked_assets(tmp_path, monkeypatch, capsys):
    for filename, _ in sources("tiny"):
        (tmp_path / filename).write_bytes(b"asset")
    mel = tmp_path / "mel_filters.npz"
    output = tmp_path / "tiny.pte"
    output.hardlink_to(mel)
    monkeypatch.setattr(sys, "argv", ["whisper", "pack", "tiny", str(tmp_path), str(output)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and "separate PTE" in capsys.readouterr().err
    assert mel.read_bytes() == b"asset"


@pytest.mark.native
def test_decoder_registration_without_delegate(pytestconfig):
    if not os.environ.get("WHISPER_KERNEL_LIBRARY"):
        pytest.skip("Set WHISPER_KERNEL_LIBRARY for registration tests")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from examples.whisper.runtime import register_decoder
rt = register_decoder()
assert register_decoder() is rt
assert "HailoDelegate" not in rt.backend_registry.registered_backend_names
assert "et_hailo::whisper_decode.out" in rt.operator_registry.operator_names
""",
        ],
        check=True,
        cwd=pytestconfig.rootpath,
        env={**os.environ, "EXECUTORCH_HAILO_LIBRARY": "/unavailable"},
    )


def test_invalid_mel_archive(tmp_path, monkeypatch, capsys):
    path = tmp_path / "mel_filters.npz"
    output = tmp_path / "tiny.pte"
    monkeypatch.setattr(sys, "argv", ["whisper", "pack", "tiny", str(tmp_path), str(output)])
    for contents in (b"", b"PK\x03\x04", None):
        with path.open("wb") as f:
            if contents is None:
                np.save(f, np.zeros((80, 201), dtype=np.float32))
            else:
                f.write(contents)
        with pytest.raises(SystemExit) as error:
            main()
        assert error.value.code == 2 and "Invalid Whisper mel filters" in capsys.readouterr().err
        assert not output.exists()
