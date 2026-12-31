# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Offline multilingual transcription with a self-contained ExecuTorch Hailo PTE."""

import codecs
import re
import struct
from pathlib import Path

import numpy as np
import torch

from .runtime import open_program

SAMPLE_RATE = 16000
DEFAULT_MAX_TOKENS = 96
MAX_TOKENS = 444
# Window in seconds and model width. CPU and Hailo use identical geometry.
VARIANTS = {"tiny": (10, 384), "base": (5, 512)}


def validate_languages(codes):
    # Position i selects decoder token 50259 + i. Never collapse a missing code.
    if (
        len(codes) != 99
        or len(set(codes)) != 99
        or any(not re.fullmatch("[a-z]{2,3}", code) for code in codes)
    ):
        raise ValueError("Invalid Whisper language table")


def _pcm_format(fmt, size):
    # wave.getsampwidth() rounds up to whole bytes and loses the valid bit count.
    if len(fmt) < 16:
        raise ValueError("Truncated WAV format")
    tag, channels, rate, byte_rate, stride, bits = struct.unpack_from("<HHIIHH", fmt)
    if tag == 0xFFFE and len(fmt) == 40:  # WAVE_FORMAT_EXTENSIBLE
        extra, valid = struct.unpack_from("<HH", fmt, 16)
        if (
            22 <= extra <= size - 18
            and valid == 16
            and fmt[24:] == bytes.fromhex("0100000000001000800000aa00389b71")
        ):
            tag = 1
    if tag != 1 or bits != 16:
        raise ValueError("Expected PCM16")
    if channels not in (1, 2) or rate not in (16000, 24000, 48000):
        raise ValueError("Expected mono or stereo WAV at 16, 24 or 48 kHz")
    if stride != channels * 2 or byte_rate != rate * stride:
        raise ValueError("Invalid PCM frame size or byte rate")
    return channels, rate


def _pcm_header(source):
    """Validate the RIFF chunks and leave the stream at the first PCM frame."""
    length = source.seek(0, 2)
    if not 44 <= length <= 1 << 30:
        raise ValueError("Invalid WAV file or size")
    source.seek(0)
    riff, size, kind = struct.unpack("<4sI4s", source.read(12))
    end = size + 8
    if riff != b"RIFF" or kind != b"WAVE" or not 44 <= end <= length:
        raise ValueError("Invalid RIFF WAV")
    channels = 0
    while source.tell() + 8 <= end:
        chunk, size = struct.unpack("<4sI", source.read(8))
        stop = source.tell() + size
        if stop > end:
            raise ValueError("Truncated WAV")
        if chunk == b"fmt ":
            channels, rate = _pcm_format(source.read(min(size, 40)), size)
        elif chunk == b"data":
            if not channels or not size or size % (2 * channels):
                raise ValueError("Invalid WAV data")
            return channels, rate, size // (2 * channels)
        source.seek(stop + (size & 1))
    raise ValueError("Missing WAV samples")


def _wav_windows(source, header, window_samples):
    channels, rate, total = header
    if window_samples is not None and (
        type(window_samples) is not int or window_samples < 1 or window_samples * rate % SAMPLE_RATE
    ):
        raise ValueError("Expected a positive window spanning whole input samples")
    offset = source.tell()
    block = (window_samples or SAMPLE_RATE * 5) * rate // SAMPLE_RATE
    # Each window sees the same 129-tap filter support as the full recording.
    margin = 0 if rate == SAMPLE_RATE else 64
    if margin:
        hz = 0.645 * 24000 / rate
        kernel = np.sinc(np.arange(-64, 65) * hz) * np.kaiser(129, 8)
        kernel /= kernel.sum()
    for start in range(0, total, block):
        end = min(start + block, total)
        left, right = min(margin, start), min(margin, total - end)
        source.seek(offset + (start - left) * channels * 2)
        size = end - start
        count = (left + size + right) * channels
        data = np.frombuffer(source.read(count * 2), "<i2")
        if data.size != count:
            raise ValueError("Truncated WAV data")
        mono = data.reshape(-1, channels).mean(axis=1) / 32768.0
        if not margin:
            yield mono
        elif window_samples is not None and not mono[left : left + size].any():
            # Speech in an adjacent window must not bleed into digital silence.
            yield np.zeros((size * SAMPLE_RATE + rate - 1) // rate)
        else:
            padded = np.pad(mono, (margin - left, margin - right))
            clean = np.convolve(padded, kernel, mode="valid")
            yield np.interp(np.arange(0, size, rate / SAMPLE_RATE), np.arange(size), clean)


def read_wav(path, *, window_samples=None):
    """Materialize mono 16 kHz audio for a caller that needs the full array."""
    with Path(path).open("rb") as source:
        header = _pcm_header(source)
        _, rate, total = header
        audio = np.empty((total * SAMPLE_RATE + rate - 1) // rate)
        start = 0
        for chunk in _wav_windows(source, header, window_samples):
            audio[start : start + len(chunk)] = chunk
            start += len(chunk)
        return audio


def log_mel(audio, filters, samples):
    if audio.ndim != 1 or not 0 < len(audio) <= samples or not np.isfinite(audio).all():
        raise ValueError("Expected one finite mono audio chunk")
    padded = np.pad(audio, (0, samples - len(audio)))
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(padded, 200, mode="reflect"), 400)[
        ::160
    ][:-1]
    # Centered frames may overlap the last sample until the left edge of
    # the 400-sample window passes it. The remaining frames are all zeros.
    active = frames[: (len(audio) + 200 + 159) // 160]
    spectrum = np.abs(np.fft.rfft(active * np.hanning(401)[:-1], axis=-1)) ** 2
    log = np.log10(np.maximum(spectrum @ filters.T, 1e-10))
    floor = log.max() - 8
    values = np.empty((len(frames), log.shape[1]), dtype=np.float32)
    values[: len(active)] = (np.maximum(log, floor) + 4) / 4
    values[len(active) :] = (max(-10.0, floor) + 4) / 4
    return torch.from_numpy(values[None, None])


class Whisper:
    """One instance owns the encoder/decoder sessions. Decode one chunk at a time."""

    def __init__(self, path, *, timeout_ms=10000, library=None, max_tokens=DEFAULT_MAX_TOKENS):
        if type(max_tokens) is not int or not 1 <= max_tokens <= MAX_TOKENS:
            raise ValueError(f"max_tokens must be in 1..{MAX_TOKENS}")
        self.max_tokens = max_tokens
        if type(timeout_ms) is not int or timeout_ms <= 0:
            raise ValueError("Expected a positive timeout in milliseconds")
        self.program, self.encoder_backend = open_program(Path(path), library, timeout_ms)
        if not {"whisper_assets", "encoder", "text_decoder"} <= self.program.method_names:
            raise ValueError("Expected a Whisper program from the Whisper pack command")
        self.assets = self.program.load_method("whisper_assets")
        assets = self.assets.execute([], clone_outputs=False)
        if len(assets) != 4:
            raise ValueError("Rebuild Whisper PTE using the Whisper pack command")
        mel, offsets, pieces, languages = assets
        if (
            mel.shape != (80, 201)
            or offsets.shape != (50258,)
            or offsets[0] != 0
            or offsets[-1] != pieces.numel()
            or torch.any(offsets[1:] < offsets[:-1])
        ):
            raise ValueError("Invalid Whisper assets")
        self.filters = mel.numpy()
        self.languages = bytes(languages.numpy()).decode("ascii").split()
        validate_languages(self.languages)
        self.offsets = offsets.tolist()
        self.pieces = bytes(pieces.numpy())
        self.encoder = self.program.load_method("encoder")
        self.decoder = self.program.load_method("text_decoder")
        self.samples = self.program.metadata("encoder").input_tensor_meta(0).sizes()[2] * 160

    @torch.no_grad()
    def decode(self, audio, language="ja", *, trace=None):
        """Return text and token IDs for up to one chunk. trace receives transient outputs."""
        if language not in self.languages:
            raise ValueError(f"Unknown Whisper language code {language}")
        if audio.ndim == 1 and 0 < len(audio) <= self.samples and not audio.any():
            return "", []
        mel = log_mel(audio, self.filters, self.samples)
        (features,) = self.encoder.execute([mel])
        if trace is not None:
            trace("encoder", [features])
        control = torch.tensor(
            [50259 + self.languages.index(language), self.max_tokens], dtype=torch.int32
        )
        (output,) = self.decoder.execute([features, control])
        if trace is not None:
            trace("text_decoder", [output])
        if output.dtype != torch.int32 or output.shape != (MAX_TOKENS + 3,):
            raise ValueError("Invalid Whisper decoder output")
        count, stop, steps = output[:3].tolist()
        if not (
            0 <= count <= self.max_tokens and stop in (0, 1, 2) and 1 <= steps <= self.max_tokens
        ):
            raise ValueError("Invalid Whisper decoder counts")
        generated = output[3 : 3 + count].tolist()
        if any(t < 0 or t >= 50257 for t in generated):
            raise ValueError("Invalid text token")
        raw = b"".join(self.pieces[self.offsets[t] : self.offsets[t + 1]] for t in generated)
        # A user-supplied limit can split the last UTF-8 codepoint.
        return codecs.getincrementaldecoder("utf-8")("replace").decode(raw, final=False), generated

    def transcribe(self, path, language="ja"):
        with Path(path).open("rb") as source:
            windows = _wav_windows(source, _pcm_header(source), self.samples)
            return "".join(self.decode(chunk, language)[0] for chunk in windows)
