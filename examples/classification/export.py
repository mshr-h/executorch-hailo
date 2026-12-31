# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Export one Torchvision classifier from local weights and calibration samples."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from executorch_hailo.compiler import Build
from executorch_hailo.lowering import dry_run, lower

WEIGHTS = {
    "resnet18": "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
    "mobilenet_v2": "7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f",
}


def classifier(name, weights):
    with weights.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != WEIGHTS[name]:
            raise ValueError(
                f"Wrong checkpoint for {name}. See ASSETS.md for the expected SHA-256."
            )
        source.seek(0)
        state = torch.load(source, map_location="cpu", weights_only=True)

    from torchvision.models import mobilenet_v2, resnet18

    model = {"resnet18": resnet18, "mobilenet_v2": mobilenet_v2}[name](weights=None)
    model.load_state_dict(state)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=WEIGHTS)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, help="Preprocessed NCHW .npy")
    parser.add_argument("--output", type=Path, help="Empty build directory")
    parser.add_argument(
        "--compiler", type=Path, help="Adapter executable (default HAILO_HEF_COMPILER)"
    )
    parser.add_argument("--timeout-s", type=float, default=1800)
    parser.add_argument("--validation-samples", type=int, default=4)
    parser.add_argument("--cache-dir", type=Path, help="Optional, private HEF cache")
    parser.add_argument(
        "--dry-run", action="store_true", help="Show static partition candidates and stop"
    )
    parser.add_argument("--fallback", choices=("portable", "xnnpack"))
    parser.add_argument("--min-partition-ops", type=int)
    parser.add_argument("--max-transfer-bytes", type=int)
    parser.add_argument("--page-size", type=int, choices=(4096, 16384, 65536), default=65536)
    args = parser.parse_args()
    if not args.dry_run and (args.output is None or args.calibration is None):
        parser.error("--output and --calibration are required for compilation")
    if (
        not args.dry_run
        and not args.fallback
        and (args.min_partition_ops is not None or args.max_transfer_bytes is not None)
    ):
        parser.error("Specify --fallback to enable partitioning")
    try:
        model = classifier(args.model, args.weights)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(f"--weights: {error}")
    try:
        _export(model, args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


def _export(model, args):
    graph = torch.export.export(model, (torch.zeros(1, 3, 224, 224),))
    if args.dry_run:
        report = dry_run(
            graph,
            min_partition_ops=1 if args.min_partition_ops is None else args.min_partition_ops,
            max_transfer_bytes=args.max_transfer_bytes,
        )
        print(json.dumps(report, indent=2))
        return
    options = Build(
        args.calibration,
        args.output,
        compiler=args.compiler,
        cache_dir=args.cache_dir,
        timeout_s=args.timeout_s,
        validation_samples=args.validation_samples,
    )
    program = lower(
        graph,
        options,
        fallback=args.fallback,
        min_partition_ops=args.min_partition_ops,
        max_transfer_bytes=args.max_transfer_bytes,
        page_size=args.page_size,
    )
    output = args.output / "model.pte"
    output.write_bytes(program.buffer)
    print(output)


if __name__ == "__main__":
    main()
