#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

# Install the matching official CPU wheels. Only the native clients and
# delegate are compiled locally. No SDK checkout or GPU is needed.
set -euo pipefail
role=${1:?Usage: tools/bootstrap.sh pi|aot|cpu WORKDIR [WHEEL_DIR]}
root=$(cd "$(dirname "$0")/.." && pwd)
case "$role" in
  pi|cpu) lock=pi; arch=aarch64 ;;
  aot) lock=aot; arch=x86_64 ;;
  *) echo "Unknown role $role" >&2; exit 2 ;;
esac
if [[ $# -gt 3 || ( $# == 3 && $role != pi ) ]]; then
  echo "A wheel directory is supported only for the pi role" >&2
  exit 2
fi
if [[ $(uname -sm) != "Linux $arch" ]]; then
  echo "The $role lock targets Linux $arch" >&2
  exit 2
fi
if [[ $role == cpu && ! -f "$root/examples/whisper/requirements.txt" ]]; then
  echo "The cpu role requires the full repository with examples/whisper" >&2
  exit 2
fi
mkdir -p "${2:?Pass a work directory}"
work=$(cd "$2" && pwd)
envdir="$work/$role"
if [[ ! -x "$envdir/bin/python" ]]; then uv venv --python 3.12 "$envdir"; fi
py="$envdir/bin/python"
export PATH="$envdir/bin:$PATH"
"$py" -P -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "Use a new Python 3.12 environment")'

# A requirements lock stores versions, not uv's per-package index settings.
# Restrict the CPU wheels to their upstream index even in a standalone sdist.
requirements="$root/tools/$lock.lock"
cpu='^(executorch|torch|torchao|torchvision)=='
mapfile -t packages < <(grep -E "$cpu" "$requirements")
uv --no-config pip install --python "$py" --no-deps --only-binary :all: \
  --default-index https://download.pytorch.org/whl/cpu "${packages[@]}"
grep -Ev "$cpu" "$requirements" | uv --no-config pip install --python "$py" --no-deps -r -
if [[ $# == 3 ]]; then
  # Resolve both local wheels against the pinned environment without consulting indexes.
  version=$(sed -n 's/^version = "\(.*\)"$/\1/p' "$root/pyproject.toml")
  uv --no-config pip install --python "$py" --no-index --find-links "$3" \
    --reinstall-package executorch-hailo --reinstall-package executorch-hailo-runtime \
    "executorch-hailo[runtime]==$version"
else
  uv --no-config pip install --python "$py" --no-deps "$root"
fi
if [[ $role == cpu ]]; then
  uv pip install --python "$py" -r "$root/examples/whisper/requirements.txt"
fi
uv pip check --python "$py"
"$py" -P -c 'from executorch.version import __version__; import sys; sys.exit(0 if __version__ == sys.argv[1] else "ExecuTorch CPU wheel mismatch")' \
  "$(sed -n 's/^executorch==//p' "$requirements")"
if [[ $role == aot ]]; then exit 0; fi
if [[ $# == 3 ]]; then
  env -u EXECUTORCH_HAILO_LIBRARY "$py" -I -m executorch_hailo doctor
  exit 0
fi

components=(-DBUILD_DELEGATE=ON -DBUILD_WHISPER=OFF)
if [[ $role == cpu ]]; then
  components=(-DBUILD_DELEGATE=OFF -DBUILD_WHISPER=ON)
fi
prefix=$("$py" -P -c 'import executorch.version as v; from pathlib import Path; print(Path(v.__file__).parent)')
cmake -S "$root" -B "$work/build-$role" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_INSTALL_PREFIX="$envdir" -DBUILD_TESTING=ON "${components[@]}"
cmake --build "$work/build-$role" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-3}"
ctest --test-dir "$work/build-$role" --output-on-failure
cmake --install "$work/build-$role"
if [[ $role == pi ]]; then
  "$py" -P -c 'from executorch_hailo import register; register()'
fi
