# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Pack or run Whisper Base and Tiny."""

import argparse
import sys
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    download = commands.add_parser("fetch", help="Download and verify model assets")
    download.add_argument("variant", choices=("base", "tiny"))
    download.add_argument("assets", type=Path)
    download.add_argument("--encoder", choices=("hailo", "cpu"), default="hailo")
    speech = commands.add_parser(
        "pack", help="Bundle a Hailo or XNNPACK encoder and an ExecuTorch CPU decoder"
    )
    speech.add_argument("variant", choices=["base", "tiny"])
    speech.add_argument("assets", type=Path)
    speech.add_argument("pte", type=Path)
    speech.add_argument(
        "--encoder",
        choices=("hailo", "cpu"),
        default="hailo",
        help="hailo (default) or cpu (ExecuTorch XNNPACK)",
    )
    speech.add_argument("--hailort-python", default=sys.executable)
    asr = commands.add_parser("transcribe", help="Transcribe a mono or stereo PCM16 WAV offline")
    asr.add_argument("pte", type=Path)
    asr.add_argument("wav", type=Path)
    asr.add_argument("--language", default="ja")
    asr.add_argument(
        "--max-tokens", type=int, default=96, help="Per-window token limit, 1..444 (default 96)"
    )
    asr.add_argument("--timeout-ms", type=int, default=10000)
    asr.add_argument("--library", type=Path)
    args = cli.parse_args()
    if args.command == "fetch":
        from .assets import fetch

        try:
            fetch(args.variant, args.assets, encoder=args.encoder)
        except (OSError, ValueError) as exc:
            cli.error(str(exc))
        return
    if args.command == "pack":
        from executorch_hailo._output import atomic_output, check_output

        from .assets import sources
        from .whisper_export import pack_whisper

        if args.pte.suffix != ".pte":
            cli.error("Specify a .pte output file")
        try:
            inputs = sources(args.variant, encoder=args.encoder)
            check_output(args.pte, (args.assets / name for name, _ in inputs))
            program = pack_whisper(
                args.variant, args.assets, python=args.hailort_python, encoder=args.encoder
            )
            with atomic_output(args.pte) as f:
                program.write_to_file(f)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            cli.error(str(exc))
        print(args.pte)
        return
    if args.command == "transcribe":
        from .whisper import Whisper

        try:
            model = Whisper(
                args.pte,
                timeout_ms=args.timeout_ms,
                library=args.library,
                max_tokens=args.max_tokens,
            )
            print(model.transcribe(args.wav, args.language))
        except (OSError, ValueError, RuntimeError) as exc:
            cli.error(str(exc) or "Invalid WAV")
        return


if __name__ == "__main__":
    main()
