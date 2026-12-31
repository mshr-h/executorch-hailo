# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

import json
import os
import struct
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

from examples.whisper.whisper import Whisper, log_mel, read_wav, validate_languages
from examples.whisper.whisper_export import pack_whisper, validate_encoder, vocabulary
from executorch_hailo import profile
from executorch_hailo.lowering import FcrHef, Stream


def test_mismatched_variants(tmp_path):
    audio = Stream("encoder/mel", (1, 1, 500, 80))
    features = Stream("encoder/features", (1, 1, 250, 512))
    encoder = FcrHef(tmp_path, (audio,), (features,))
    validate_encoder(encoder, 5, 512)
    with pytest.raises(ValueError, match="mismatch"):
        validate_encoder(encoder, 10, 384)
    extra = Stream("encoder/extra", audio.shape)
    with pytest.raises(ValueError, match="mismatch"):
        validate_encoder(FcrHef(tmp_path, (audio, extra), (features,)), 5, 512)
    wrong = Stream(features.name, (1, 1, 250, 384))
    with pytest.raises(ValueError, match="mismatch"):
        validate_encoder(FcrHef(tmp_path, (audio,), (wrong,)), 5, 512)
    with pytest.raises(ValueError, match="variant"):
        pack_whisper("base.en", tmp_path)


@pytest.mark.parametrize("rate,channels", [(16000, 1), (24000, 2), (48000, 1)])
def test_pcm(tmp_path, rate, channels):
    path = tmp_path / "pcm.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((channels, 2, rate, 0, "NONE", ""))
        data = np.full((rate // 10, channels), 8192, dtype="<i2")
        if channels == 2:
            data[:, 1] *= -1
        f.writeframes(data.tobytes())
    samples = read_wav(path)
    assert samples.shape == (1600,)
    np.testing.assert_allclose(samples[100:-100], 0.25 if channels == 1 else 0.0, atol=1e-6)


@pytest.mark.parametrize(
    "n,rate,width,channels",
    [(0, 16000, 2, 1), (10, 44100, 2, 1), (10, 16000, 1, 1), (10, 16000, 2, 3)],
)
def test_invalid_pcm(tmp_path, n, rate, width, channels):
    path = tmp_path / "bad.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((channels, width, rate, 0, "NONE", ""))
        f.writeframes(bytes(n * channels * width))
    with pytest.raises(ValueError):
        read_wav(path)


def test_invalid_bit_depth_and_partial_frame(tmp_path):
    path = tmp_path / "bad.wav"
    fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    guid = bytes.fromhex("0100000000001000800000aa00389b71")
    ext = struct.pack("<H", 0xFFFE) + fmt[2:] + struct.pack("<HHI", 22, 12, 4) + guid
    for header, size in ((fmt[:-2] + b"\x0c\x00", 40), (ext, 40), (fmt, 41)):
        body = b"WAVEfmt " + struct.pack("<I", len(header)) + header
        body += b"data" + struct.pack("<I", size) + bytes(size)
        path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
        with pytest.raises(ValueError, match="PCM16|WAV data"):
            read_wav(path)


def test_mel():
    filters = np.ones((80, 201), dtype=np.float32)
    output = log_mel(np.zeros(1), filters, 80000)
    assert output.shape == (1, 1, 500, 80) and output.is_contiguous()
    assert output.dtype == torch.float32 and torch.all(output == -1.5)
    for clip in (np.ones((2, 3)), np.ones(80001), np.array([]), np.array([np.nan])):
        with pytest.raises(ValueError):
            log_mel(clip, filters, 80000)


@pytest.mark.parametrize("samples", [80000, 160000])
def test_mel_matches_full_window(samples):
    # Independent full-window reference, including the reflected right edge.
    rng = np.random.default_rng(42)
    filters = rng.random((80, 201), dtype=np.float32)
    filters[0] = 0
    window = np.hanning(401)[:-1]
    for length in (1, 120, 121, 12345, samples - 360, samples - 1, samples):
        audio = rng.uniform(-1, 1, length)
        full = np.pad(audio, (0, samples - length))
        view = np.lib.stride_tricks.sliding_window_view(np.pad(full, 200, mode="reflect"), 400)
        power = np.abs(np.fft.rfft(view[::160][:-1] * window, axis=-1)) ** 2
        log = np.log10(np.maximum(power @ filters.T, 1e-10))
        expected = ((np.maximum(log, log.max() - 8) + 4) / 4).astype(np.float32)
        actual = log_mel(audio, filters, samples)
        assert actual.shape == (1, 1, samples // 160, 80)
        assert actual.is_contiguous() and actual.dtype == torch.float32
        np.testing.assert_allclose(actual[0, 0].numpy(), expected, atol=1e-7, rtol=0)


@pytest.mark.parametrize("invalid", [False, True, 0, -1, 445, 1.2, "10", None])
def test_invalid_max_tokens(invalid):
    with pytest.raises(ValueError, match="max_tokens"):
        Whisper("missing.pte", max_tokens=invalid)


def test_invalid_timeout():
    with pytest.raises(ValueError, match="timeout"):
        Whisper("missing.pte", timeout_ms=0)


def test_unverified_tokenizer(tmp_path):
    path = tmp_path / "tokenizer.json"
    swapped = [{"id": 50259, "content": "<|ja|>"}, {"id": 50266, "content": "<|en|>"}]
    for entries in (swapped, None):
        path.write_text(json.dumps({"added_tokens": entries}))
        with pytest.raises(ValueError, match="SHA256 mismatch for tokenizer.json"):
            vocabulary(path)


def test_pte_language_table():
    from itertools import product
    from string import ascii_lowercase

    pairs = product(ascii_lowercase, repeat=2)
    codes = ["".join(next(pairs)) for _ in range(99)]
    validate_languages(codes)
    for tail in ([], [""], ["a b"], ["aa"], ["abcd"]):
        with pytest.raises(ValueError, match="language"):
            validate_languages(codes[:-1] + tail)


@pytest.mark.hardware
@pytest.mark.parametrize("name", ["tiny", "base"])
def test_transcription(name):
    directory = os.environ.get("HAILO_TEST_WHISPER")
    wav = os.environ.get("HAILO_TEST_WAV")
    if not directory or not wav:
        pytest.skip("Set HAILO_TEST_WHISPER and HAILO_TEST_WAV for speech tests")
    model = Whisper(Path(directory) / f"{name}.pte")
    assert model.samples == (160000 if name == "tiny" else 80000)
    samples = read_wav(wav)[: model.samples]
    assert samples.any(), "HAILO_TEST_WAV must contain speech"
    with pytest.raises(ValueError, match="language"):
        model.decode(samples, "invalid")
    steps = {}

    def check(label, tensors):
        assert all(torch.isfinite(t).all() for t in tensors)
        (output,) = tensors
        steps[label] = output[:3].tolist() if label == "text_decoder" else None

    with profile() as stats:
        assert model.decode(np.zeros(model.samples)) == ("", [])
        text, ids = model.decode(samples, trace=check)
    assert stats["calls"] == 1
    assert text and len(ids) >= 2
    assert set(steps) == {"encoder", "text_decoder"}
    count, stop, decisions = steps["text_decoder"]
    assert count == len(ids) and stop != 1 and decisions < model.max_tokens
    assert model.max_tokens == 96
    assert model.program.method_names == {"whisper_assets", "encoder", "text_decoder"}
    assert model.program.metadata("text_decoder").input_tensor_meta(1).sizes() == (2,)
    assert all(t < 50257 for t in ids)
    assert model.decode(samples) == (text, ids)
    model.max_tokens = 1
    assert model.decode(samples, trace=check)[1] == ids[:1]
    assert steps["text_decoder"] == [1, 1, 1]
    model.max_tokens = 444
    assert model.decode(samples) == (text, ids)


def test_multiple_chunks(tmp_path):
    path = tmp_path / "many.wav"
    model = Whisper.__new__(Whisper)
    model.samples = 80000
    model.languages = ["en"]
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(2 * 80001))
    assert model.transcribe(path, "en") == ""
    model.decode = lambda x, language: (f"{language}={len(x)} ", [])
    assert model.transcribe(path, "en") == "en=80000 en=1 "


@pytest.mark.parametrize("rate", [24000, 48000])
def test_streamed_audio_matches_full_filter(tmp_path, rate):
    path = tmp_path / "pcm.wav"
    pcm = np.random.default_rng(42).integers(-32768, 32768, (2 * rate + 7, 2), dtype="<i2")
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 2, rate, 0, "NONE", ""))
        f.writeframes(pcm.tobytes())
    # Independent full-file reference includes samples from both sides of each boundary.
    kernel = np.sinc(np.arange(-64, 65) * (0.645 * 24000 / rate)) * np.kaiser(129, 8)
    clean = np.convolve(pcm.mean(axis=1) / 32768.0, kernel / kernel.sum(), mode="same")
    expected = np.interp(np.arange(0, len(clean), rate / 16000), np.arange(len(clean)), clean)
    np.testing.assert_allclose(read_wav(path, window_samples=16000), expected, atol=1e-15, rtol=0)


@pytest.mark.parametrize("rate", [24000, 48000])
def test_silent_windows_next_to_speech(tmp_path, rate):
    path = tmp_path / "boundary.wav"
    pcm = np.zeros(rate * 2 + 1, dtype="<i2")
    pcm[rate : 2 * rate] = 1  # Even the quietest nonzero PCM must be preserved.
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes(pcm.tobytes())
    samples = read_wav(path, window_samples=16000)
    assert samples.size == 32001 and not samples[:16000].any() and samples[-1] == 0
    np.testing.assert_array_equal(samples[16000:-1], read_wav(path)[16000:-1])
