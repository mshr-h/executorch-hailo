# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Compare the two classifier clients to HailoRT with caller-provided files."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def samples(path):
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.shape[1:] != (3, 224, 224) or not len(data) or data.dtype != np.float32:
        raise ValueError("Expected nonempty float32 NCHW [N,3,224,224] inputs")
    for row in data:
        if not np.isfinite(row).all():
            raise ValueError("Non-finite image")
    return data


def direct(hef, images, output):
    import hailo_platform as h

    network = h.HEF(str(hef))
    (src,) = network.get_input_vstream_infos()
    (dst,) = network.get_output_vstream_infos()
    with h.VDevice() as device:
        config = h.ConfigureParams.create_from_hef(network, interface=h.HailoStreamInterface.PCIe)
        (group,) = device.configure(network, config)
        inputs = h.InputVStreamParams.make(group, format_type=h.FormatType.FLOAT32)
        outputs = h.OutputVStreamParams.make(group, format_type=h.FormatType.FLOAT32)
        with (
            h.InferVStreams(group, inputs, outputs) as streams,
            group.activate(group.create_params()),
            Path(output).open("wb") as file,
        ):
            for row in samples(images):
                data = np.ascontiguousarray(row.transpose(1, 2, 0)[None])
                logits = streams.infer({src.name: data})[dst.name]
                if logits.shape != (1, 1000) or logits.dtype != np.float32:
                    raise ValueError("Expected one float32 [1,1000] output")
                logits.tofile(file)


def compare(reference, actual):
    if reference.shape != actual.shape or not (
        np.isfinite(reference).all() and np.isfinite(actual).all()
    ):
        raise ValueError("Invalid logits")
    np.testing.assert_allclose(actual, reference, rtol=1e-5, atol=1e-5, equal_nan=False)
    return {
        "max_abs": float(np.abs(actual - reference).max()),
        "different": int(np.count_nonzero(actual != reference)),
        "same_top1": int(np.count_nonzero(actual.argmax(1) == reference.argmax(1))),
    }


def verify(args):
    import torch

    from executorch_hailo import register
    from executorch_hailo.lowering import inspect_pte

    (info,) = inspect_pte(args.pte, verbose=True)
    with args.hef.open("rb") as file:
        if info["sha256"] != hashlib.file_digest(file, "sha256").hexdigest():
            raise ValueError("HEF does not match the PTE")
    if info["batch"] != 1 or info["method"] != "forward":
        raise ValueError("Expected a batch-one forward method")
    images = samples(args.images)
    # Each process releases its device before the next one starts.
    with tempfile.TemporaryDirectory() as workdir:
        raw = Path(workdir) / "reference.f32"
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")
        }
        subprocess.run(
            [args.hailort_python, __file__, "--direct", args.hef, args.images, raw],
            check=True,
            env=env,
        )
        reference = np.fromfile(raw, np.float32).reshape(len(images), 1000)
        with tempfile.TemporaryFile() as source, tempfile.TemporaryFile() as result:
            images.tofile(source)
            source.seek(0)
            subprocess.run(
                [args.runner.resolve(), args.pte],
                stdin=source,
                stdout=result,
                check=True,
                env={**env, "PATH": "/nonexistent"},
            )
            result.seek(0)
            cpp = np.fromfile(result, np.float32).reshape(len(images), 1000)
    program = register().load_program(args.pte)
    method = program.load_method("forward")
    python = np.empty_like(reference)
    for i, row in enumerate(images):
        (out,) = method.execute([torch.from_numpy(row[None].copy(order="C"))])
        if out.dtype != torch.float32 or out.shape != (1, 1000):
            raise ValueError("Expected one float32 [1,1000] output")
        python[i] = out.numpy()[0]
    return {
        "samples": len(images),
        "logits": int(reference.size),
        "python": compare(reference, python),
        "cpp": compare(reference, cpp),
    }


def main():
    if sys.argv[1:2] == ["--direct"]:
        direct(*sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pte", "hef", "images", "runner"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--hailort-python", type=Path, required=True)
    print(json.dumps(verify(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
