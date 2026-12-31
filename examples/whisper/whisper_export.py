# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Pack a Hailo-8L or CPU encoder, ExecuTorch CPU decoder and transcription assets into one PTE."""

import hashlib
import json
import sys
import zipfile
import zlib
from pathlib import Path

import numpy as np
import torch
from executorch.exir import ExecutorchBackendConfig, to_edge_transform_and_lower
from executorch.exir.passes.memory_planning_pass import MemoryPlanningPass

from .assets import CHECKSUMS
from .whisper import DEFAULT_MAX_TOKENS, VARIANTS
from .whisper_decoder import Decoder


def vocabulary(path):
    """Store only decode data, indexed by token ID, including partial UTF-8 bytes."""
    # Both decoders depend on the exact token IDs. Parse only the bytes we checked.
    raw_json = Path(path).read_bytes()
    if hashlib.sha256(raw_json).hexdigest() != CHECKSUMS["tokenizer.json"]:
        raise ValueError("SHA256 mismatch for tokenizer.json. Use the file listed in ASSETS.md")
    data = json.loads(raw_json)
    special = {entry["id"]: entry["content"] for entry in data["added_tokens"]}
    languages = " ".join(special[i][2:-2] for i in range(50259, 50358))
    raw = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    inverse = {chr(b): b for b in raw}
    inverse.update({chr(256 + i): b for i, b in enumerate(sorted(set(range(256)) - raw))})
    words = {i: s for s, i in data["model"]["vocab"].items()}
    offsets, pieces = [0], bytearray()
    for i in range(50257):
        pieces.extend(inverse[c] for c in words[i])
        offsets.append(len(pieces))
    return (
        torch.tensor(offsets, dtype=torch.int32),
        torch.frombuffer(pieces, dtype=torch.uint8),
        torch.tensor(list(languages.encode("ascii")), dtype=torch.uint8),
    )


def _mel_filters(path):
    try:
        archive = np.load(path, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("Expected an NPZ archive")
        with archive:
            mel = archive["mel_80"]
    except (EOFError, KeyError, ValueError, zipfile.BadZipFile, zlib.error) as error:
        raise ValueError("Invalid Whisper mel filters") from error
    if (
        not isinstance(mel, np.ndarray)
        or mel.dtype != np.float32
        or mel.shape != (80, 201)
        or not np.isfinite(mel).all()
    ):
        raise ValueError("Invalid Whisper mel filters")
    return torch.from_numpy(mel)


def validate_encoder(encoder, seconds, width):
    from executorch_hailo.lowering import FcrHef

    if not isinstance(encoder, FcrHef) or (
        [p.shape for p in encoder.inputs] != [(1, 1, 100 * seconds, 80)]
        or [p.shape for p in encoder.outputs] != [(1, 1, 50 * seconds, width)]
    ):
        raise ValueError("Whisper encoder or variant mismatch")


def pack_whisper(variant, directory, *, python=sys.executable, encoder="hailo"):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown Whisper variant {variant}")
    if encoder not in ("hailo", "cpu"):
        raise ValueError("Expected encoder='hailo' or 'cpu'")
    path = Path(directory)
    seconds, width = VARIANTS[variant]
    assets = (_mel_filters(path / "mel_filters.npz"), *vocabulary(path / "tokenizer.json"))
    if encoder == "cpu":
        from .whisper_encoder import export_cpu_encoder

        graph, partitioner = export_cpu_encoder(variant, path)
    else:
        from executorch_hailo.lowering import HailoPartitioner, Hef, export_hef

        hef = Hef.inspect(path / f"whisper_{variant}_{seconds}s_encoder.hef", python=python)
        validate_encoder(hef, seconds, width)
        graph, partitioner = export_hef(hef), HailoPartitioner(hef)
    decoder = torch.export.export(
        Decoder(path / f"{variant}.safetensors", width).eval(),
        (
            torch.zeros(1, 1, 50 * seconds, width),
            torch.tensor([50266, DEFAULT_MAX_TOKENS], dtype=torch.int32),
        ),
    )
    edge = to_edge_transform_and_lower(
        {"encoder": graph, "text_decoder": decoder},
        partitioner={"encoder": [partitioner], "text_decoder": []},
        constant_methods={"whisper_assets": assets},
    )
    program = edge.to_executorch(
        config=ExecutorchBackendConfig(
            memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False)
        )
    )
    if encoder == "cpu":
        plan = next(p for p in program.executorch_program.execution_plan if p.name == "encoder")
        if [d.id for d in plan.delegates] != ["XnnpackBackend"] or plan.operators:
            raise RuntimeError("Expected the complete Whisper encoder in one XNNPACK delegate")
    return program
