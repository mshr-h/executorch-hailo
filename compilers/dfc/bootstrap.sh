#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: bash bootstrap.sh DFC_WHEEL [NEW_VENV]" >&2
    exit 2
fi
root="$(cd "$(dirname "$0")" && pwd)"
wheel="$(realpath "$1")"
venv="${2:-$root/.venv}"
if [[ "$(uname -sm)" != "Linux x86_64" ]]; then
    echo "This DFC environment requires Linux x86_64" >&2
    exit 2
fi
if [[ -e "$venv" || -L "$venv" ]]; then
    echo "Select a new virtual environment path. Already exists: $venv" >&2
    exit 2
fi
expected=f539ebb5997149ec68ca443a547196a03d28c624fbb072fdcd22a7d37fad9fb1
if [[ ! -f "$wheel" || "$(sha256sum < "$wheel" | cut -d' ' -f1)" != "$expected" ]]; then
    echo "Expected the pinned DFC 3.34.0 Linux x86_64 wheel. Check its origin and SHA-256." >&2
    exit 2
fi
uv venv --python 3.12 "$venv"
python="$venv/bin/python"
uv pip install --python "$python" --no-deps -r "$root/requirements.lock" "$wheel"
uv pip install --python "$python" --no-deps "$root"
uv pip check --python "$python"
printf 'export HAILO_HEF_COMPILER=%q\n' "$(realpath "$venv")/bin/executorch-hailo-dfc"
