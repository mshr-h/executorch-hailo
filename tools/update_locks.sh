#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

# Regenerate both host locks. Preserve existing pins by default.
# The optional DFC mode takes the proprietary wheel locally and never records it.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:---refresh}
case "$mode" in
  --check|--refresh|--upgrade) [[ $# -le 1 ]] || exit 2 ;;
  --dfc) shift; wheel=$(realpath "${1:?Pass the local DFC wheel}"); shift ;;
  *) echo "Usage: $0 [--check|--refresh|--upgrade|--dfc WHEEL [PACKAGE...]]" >&2; exit 2 ;;
esac
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
args=(--no-header --no-annotate --python-version 3.12 --prerelease disallow)
write_lock() {
  local dest=$1
  shift
  local pins="$tmp/pins.txt" candidate="$tmp/candidate"
  if [[ -f $dest ]]; then cp "$dest" "$pins"; else : > "$pins"; fi
  uv --no-config pip compile "${args[@]}" "$@" --output-file "$pins" >/dev/null
  {
    head -n 3 tools/requirements/common.in
    cat "$pins"
  } > "$candidate"
  if [[ $mode == --check ]]; then diff -u "$dest" "$candidate"; else cp "$candidate" "$dest"; fi
}

if [[ $mode == --dfc ]]; then
  expected=$(sed -n 's/^expected=//p' compilers/dfc/bootstrap.sh)
  [[ $(sha256sum < "$wheel" | cut -d' ' -f1) == "$expected" ]] || {
    echo "Expected the pinned DFC wheel" >&2; exit 2;
  }
  for package in "$@"; do args+=(--upgrade-package "$package"); done
  printf '%s\n' "$wheel" | write_lock compilers/dfc/requirements.lock \
    --python-platform x86_64-unknown-linux-gnu --no-emit-package hailo-dataflow-compiler \
    - compilers/dfc/pyproject.toml
  exit 0
fi
if [[ $mode == --upgrade ]]; then args+=(--upgrade); fi
write_lock tools/pi.lock --python-platform aarch64-unknown-linux-gnu \
  pyproject.toml --extra test tools/requirements/pi.in
write_lock tools/aot.lock --python-platform x86_64-unknown-linux-gnu \
  pyproject.toml --extra test --extra aot --group vision tools/requirements/aot.in
