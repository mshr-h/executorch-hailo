# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Run the installed adapter with an actual GPU from an independent AOT environment."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from executorch_hailo.compiler import Build
from executorch_hailo.lowering import lower


def smoke(directory, *, verbose=False, hybrid=False):
    torch.manual_seed(0 if hybrid else 42)
    data = np.random.default_rng(42).random((1024, 3, 32, 32), dtype=np.float32)
    path = directory / "calibration.npy"
    np.save(path, data)

    def block(channels):
        return torch.nn.Sequential(
            torch.nn.Conv2d(channels, 16, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(16, 16, 3, stride=1 if hybrid else 2, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(16, 8, 1),
        )

    model = (
        torch.nn.Sequential(block(3), torch.nn.Tanh(), block(8), torch.nn.Tanh())
        if hybrid
        else block(3)
    ).eval()
    graph = torch.export.export(model, (torch.from_numpy(data[:1]),))
    work = directory / "work"
    options = {"fallback": "xnnpack", "min_partition_ops": 3, "page_size": 4096} if hybrid else {}
    try:
        program = lower(graph, Build(path, work, timeout_s=600), **options)
    except Exception:
        for log in work.rglob("compiler.log") if verbose else ():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 2048))
                print(stream.read().decode(errors="replace"), file=sys.stderr)
        raise
    (plan,) = program.executorch_program.execution_plan
    expected = ["HailoDelegate", "XnnpackBackend"] * 2 if hybrid else ["HailoDelegate"]
    assert [d.id for d in plan.delegates] == expected and not plan.operators
    if hybrid:
        activations = np.load(work / "activation_0.npy", mmap_mode="r")
        with torch.no_grad():
            for row, actual in zip(data, activations, strict=True):
                ref = model[:2](torch.from_numpy(row[None]))
                torch.testing.assert_close(ref[0], torch.from_numpy(actual.copy()))
    pte = program.buffer
    for part in [work / "hailo_0", work / "hailo_1"] if hybrid else [work]:
        assert pte.count((part / "network.hef").read_bytes()) == 1
    assert str(directory).encode() not in pte
    assert "tensorflow" not in sys.modules and "hailo_sdk_client" not in sys.modules
    print("HailoDelegate smoke test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true", help="Show local compiler errors")
    parser.add_argument(
        "--hybrid", action="store_true", help="Compile two regions with XNNPACK between them"
    )
    args = parser.parse_args()
    with TemporaryDirectory(prefix="dfc-test-") as temp:
        smoke(Path(temp), verbose=args.verbose, hybrid=args.hybrid)
