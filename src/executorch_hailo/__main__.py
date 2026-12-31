# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Build Hailo PTEs and run preprocessed tensors."""

import argparse
import json
import sys
from pathlib import Path

from ._output import atomic_output, check_output
from .compiler import CHECK_TIMEOUT_S, check_compiler


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    diagnosis = commands.add_parser("doctor", help="Check the native runtime and registration")
    diagnosis.add_argument("--library", type=Path)
    diagnosis.add_argument("--device", action="store_true", help="Also scan for a Hailo device")
    diagnosis.add_argument("--verbose", action="store_true", help="Show local paths and details")
    inspect = commands.add_parser("inspect", help="Verify Hailo PTE metadata without a device")
    inspect.add_argument("pte", type=Path)
    inspect.add_argument(
        "--verbose", action="store_true", help="Include stream names and HEF hashes"
    )
    check = commands.add_parser("check-compiler", help="Probe an external compiler without a model")
    check.add_argument("--compiler", type=Path, help="Adapter path (default HAILO_HEF_COMPILER)")
    check.add_argument("--timeout-s", type=float, default=CHECK_TIMEOUT_S)
    check.add_argument(
        "--verbose",
        action="store_true",
        help="Show adapter details and failure diagnostics for private troubleshooting",
    )
    pack = commands.add_parser("pack", help="Read HailoRT metadata and create a PTE")
    pack.add_argument("hef", type=Path)
    pack.add_argument("pte", type=Path)
    pack.add_argument("--hailort-python", default=sys.executable)
    pack.add_argument("--batch-size", type=int, default=1, help="Fixed PTE batch size (1–63)")
    pack.add_argument("--input-layout", choices=("nchw", "nhwc"), default="nchw")
    pack.add_argument(
        "--quantized", action="store_true", help="Use raw UINT8 HEF streams (requires NHWC)"
    )
    pack.add_argument("--page-size", type=int, choices=(4096, 16384, 65536), default=65536)
    resize = commands.add_parser("rebatch", help="Change the fixed batch of a Hailo PTE")
    resize.add_argument("source", type=Path)
    resize.add_argument("pte", type=Path)
    resize.add_argument("--batch-size", type=int, required=True)
    resize.add_argument("--page-size", type=int, choices=(4096, 16384, 65536))
    plan = commands.add_parser(
        "dry-run", help="Plan Hailo partitions for a trusted torch.export file"
    )
    plan.add_argument("program", type=Path)
    plan.add_argument("--min-partition-ops", type=int, default=1)
    plan.add_argument("--max-transfer-bytes", type=int)
    run = commands.add_parser(
        "run", help="Execute forward on contiguous float32 or uint8 .npy inputs"
    )
    run.add_argument("pte", type=Path)
    run.add_argument("first_input", type=Path, metavar="input")
    run.add_argument("outputs", type=Path, help="Destination NumPy .npz")
    run.add_argument(
        "--input",
        action="append",
        default=[],
        type=Path,
        help="Additional .npy input in method order",
    )
    run.add_argument("--timeout-ms", type=int, default=10000)
    run.add_argument("--library", type=Path)
    run.add_argument("--profile", action="store_true")
    run.add_argument("--no-direct-io", action="store_true")
    args = cli.parse_args()
    try:
        _run(cli, args)
    except (OSError, RuntimeError, ValueError) as error:
        cli.error(str(error))


def _run(cli, args):
    if args.command == "doctor":
        from .runtime import doctor

        result = doctor(args.library, device=args.device, verbose=args.verbose)
        print(json.dumps(result, indent=2))
        if not result["registered"] or result.get("error") or result.get("device") is False:
            cli.exit(1)
    elif args.command == "inspect":
        from .lowering import inspect_pte

        try:
            info = inspect_pte(args.pte, verbose=args.verbose)
        except Exception as error:
            if args.verbose:
                cli.error(str(error))
            cli.error("Invalid or unreadable Hailo PTE. Repack with this version or use --verbose")
        print(json.dumps(info, indent=2))
    elif args.command == "dry-run":
        import zipfile

        import torch
        from torch.export.pt2_archive import is_pt2_package

        # torch.export.load logs a traceback before falling back to its ZIP reader.
        if not is_pt2_package(str(args.program)):
            cli.error("Expected a torch.export archive saved with torch.export.save")
        from .lowering import dry_run

        try:
            program = torch.export.load(args.program)
        except (zipfile.BadZipFile, KeyError, RuntimeError, ValueError) as error:
            raise ValueError("Invalid torch.export archive") from error
        plan = dry_run(
            program,
            min_partition_ops=args.min_partition_ops,
            max_transfer_bytes=args.max_transfer_bytes,
        )
        print(json.dumps(plan, indent=2))
    elif args.command == "check-compiler":
        info = check_compiler(args.compiler, timeout_s=args.timeout_s, verbose=args.verbose)
        print(json.dumps(info, indent=2))
    elif args.command in {"pack", "rebatch"}:
        from .lowering import MAX_BATCH_SIZE, Hef, from_hef, rebatch

        if not 1 <= args.batch_size <= MAX_BATCH_SIZE:
            cli.error(f"--batch-size must be in [1, {MAX_BATCH_SIZE}]")
        source = args.hef if args.command == "pack" else args.source
        if args.pte.suffix != ".pte":
            cli.error("Specify a .pte output file")
        check_output(args.pte, [source])
        if args.command == "pack":
            model = Hef.inspect(source, python=args.hailort_python)
            program = from_hef(
                model,
                batch_size=args.batch_size,
                page_size=args.page_size,
                input_layout=args.input_layout,
                quantized=args.quantized,
            )
        else:
            program = rebatch(
                source,
                batch_size=args.batch_size,
                page_size=args.page_size,
            )
        with atomic_output(args.pte) as file:
            file.write(program.buffer)
        print(args.pte, f"batch_size={args.batch_size}")
    else:
        from contextlib import nullcontext

        import numpy as np
        import torch

        from .runtime import profile, register

        if args.timeout_ms < 1:
            cli.error("--timeout-ms must be positive")
        paths = [args.first_input, *args.input]
        # NumPy appends .npz to path arguments but leaves file objects alone.
        output = args.outputs
        if not str(output).endswith(".npz"):
            output = Path(f"{output}.npz")
        check_output(output, [args.pte, *paths])
        options = {"HailoDelegate": {"timeout_ms": args.timeout_ms}}
        if args.no_direct_io:
            options["HailoDelegate"]["direct_io"] = 0
        program = register(args.library).load_program(args.pte, backend_options=options)
        if "forward" not in program.method_names:
            cli.error("Expected a program with a forward method")
        meta = program.metadata("forward")
        if meta.num_inputs() != len(paths):
            cli.error(f"Expected {meta.num_inputs()} inputs. Use --input for additional tensors")
        tensors = []
        for i, path in enumerate(paths):
            info = meta.input_tensor_meta(i)
            expected = tuple(info.sizes())
            dtype = {"uint8": np.uint8, "float32": np.float32}.get(info.dtype_name())
            if dtype is None:
                cli.error(f"Expected float32 or uint8 metadata at input {i}")
            try:
                with path.open("rb") as f:
                    data = np.lib.format.read_array(f, allow_pickle=False)
            except (OSError, EOFError, ValueError) as error:
                cli.error(f"Cannot read .npy input {i}: {error}")
            if data.dtype != dtype or not data.flags.c_contiguous or data.shape != expected:
                cli.error(f"Expected contiguous {dtype.__name__} {expected} at input {i}")
            tensors.append(torch.from_numpy(data))
        method = program.load_method("forward")
        with profile(args.library) if args.profile else nullcontext() as counters:
            outputs = method.execute(tensors)
        if args.profile:
            print(json.dumps(counters, indent=2))
        with atomic_output(output) as file:
            np.savez(file, *(np.asarray(t) for t in outputs))


if __name__ == "__main__":
    main()
