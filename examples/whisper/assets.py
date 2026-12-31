# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Fetch and verify only the input files for the selected multilingual Whisper model."""

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

ZOO = "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.19.0/hailo8l/"
MEL = (
    "https://raw.githubusercontent.com/openai/whisper/"
    "31243bad24cc746f07d4c8bfdd2d974872cb1803/whisper/assets/mel_filters.npz"
)
REVISIONS = {
    "base": "e37978b90ca9030d5170a5c07aadb050351a65bb",
    "tiny": "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
}
TOKENIZER = f"https://huggingface.co/openai/whisper-tiny/resolve/{REVISIONS['tiny']}/tokenizer.json"
CHECKSUMS = {
    "base.safetensors": "07cadb9f25677c8d50df603e66a98fbd842cce45047139baeb16e6219a1e807b",
    "tiny.safetensors": "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395",
    "whisper_base_5s_encoder.hef": "85cafc2f9d30f1a1e0d70c3d5cafe34b8fd03401a1ce4484f0bd66f41940cf36",
    "whisper_tiny_10s_encoder.hef": "a308cabf6e6fdd19352bbb926e21bbcf5241fd3fa7b094d6ef1926fc8cd58b6a",
    "mel_filters.npz": "7450ae70723a5ef9d341e3cee628c7cb0177f36ce42c44b7ed2bf3325f0f6d4c",
    "tokenizer.json": "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566",
}


def sources(model, *, encoder="hailo"):
    yield (
        f"{model}.safetensors",
        f"https://huggingface.co/openai/whisper-{model}/resolve/{REVISIONS[model]}/model.safetensors",
    )
    yield "mel_filters.npz", MEL
    yield "tokenizer.json", TOKENIZER
    if encoder == "cpu":
        return
    for name in CHECKSUMS:
        if name.endswith("_encoder.hef") and f"_{model}_" in name:
            yield name, ZOO + name


def verify(file, expected):
    with file.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch for {file}")


def fetch(model, directory, *, encoder="hailo"):
    directory.mkdir(exist_ok=True, parents=True)
    for name, url in sources(model, encoder=encoder):
        path = directory / name
        if path.exists():
            verify(path, CHECKSUMS[name])
        else:
            with tempfile.TemporaryDirectory(dir=directory) as temp:
                output = Path(temp) / name
                with urllib.request.urlopen(url, timeout=60) as response, output.open("wb") as f:
                    shutil.copyfileobj(response, f)
                verify(output, CHECKSUMS[name])
                output.replace(path)
        print(path, flush=True)
