<!--
SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
SPDX-License-Identifier: MIT
-->

# Security and privacy

Treat HEFs, PTEs, SDKs, external compiler executables and native plugins as
trusted code. Use trusted paths and isolated environments. Check file origins
and hashes before loading models. The example fetcher verifies known files.
Manual packing accepts caller-supplied assets. Do not process untrusted media
or run unreviewed changes on a machine with attached devices or private data.

Keep compiler working directories private. They may contain model weights,
calibration paths and raw SDK diagnostics. The normal `check-compiler` command
prints a short protocol summary. Use `--verbose` only for local diagnosis.
Inspect any CLI output before sharing it, including file paths, transcripts,
token IDs and error messages from native libraries.

Use private security reporting when enabled by the repository host.
If unavailable, ask a maintainer for a private contact channel without sharing
sensitive details. Include affected versions, expected behavior and a minimal
synthetic reproducer. Keep recordings, proprietary models, secrets, device
identifiers and unsanitized logs out of public reports.
