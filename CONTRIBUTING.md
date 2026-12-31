<!--
SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
SPDX-License-Identifier: MIT
-->

# Contributing

This is an independent source project. Keep the Python package, public native
interface and tests usable without the examples. Put model-specific behavior,
dependencies and tests under an opt-in example. Describe the input contract and
cite the exact source, revision, license information and expected checksum of
any recommended external assets. Downloads must be explicit.

Submit only work you have the right to license. By contributing original code
you agree to its distribution under the project's MIT license. Include SPDX
copyright and license lines. Preserve upstream notices and describe the origin
and modifications of any third-party code. Keep vendor headers byte-identical
where possible. Update the relevant third-party notices and REUSE annotations
when changing vendored files.

Use synthetic inputs in tests. Keep models, HEFs, PTEs, SDKs, private headers,
credentials, local paths, data, transcripts, calibration records, device logs
and benchmark results out of submissions. Review the staged diff and the exact
allowlist in `tools/release-files.txt`. Each new path needs explicit review.
For files that belong in a Python distribution, also check the corresponding
`pyproject.toml` and the expected archive contents in `tools/check_release.py`.

## Local checks

Run from the repository root with a bootstrapped environment. Set
`WORK` to a scratch directory outside the checkout.

```bash
uvx ruff==0.17.8 check --no-cache src tests examples tools compilers/dfc
uvx ruff==0.17.8 format --no-cache --check src tests examples tools compilers/dfc
uvx reuse==6.3.0 lint
python tools/check_dependencies.py
bash tools/update_locks.sh --check
python -m unittest discover -s tools
python tools/check_release.py --preview
PYTHONPATH=compilers/dfc/src uv run --isolated --no-project --python 3.12 \
  --with numpy==1.26.4 --with onnx==1.16.0 \
  python -m unittest discover -s compilers/dfc/tests
cmake -S . -B "$WORK/check" -DBUILD_DELEGATE=OFF -DBUILD_TESTING=ON
cmake --build "$WORK/check"
ctest --test-dir "$WORK/check" --output-on-failure
PYTHONPATH=src python -m pytest tests -m "not hardware and not native"
```

The bootstrap script installs a snapshot of the package. Use `PYTHONPATH=src`
to test edits in the checkout. Unset it when testing installed wheels.
The Pi environment runs the core tests without ONNX. Use the AOT environment
for ONNX tests. For synthetic Python example tests, install the example
requirements with uv and add `examples` to the pytest paths. Format original
C++ sources with clang-format 23 and the repository's style. Leave vendored
headers unchanged.

Keep the DFC adapter installable independently of the core. Its unit tests
must run without the vendor SDK or a GPU. Use the adapter's local smoke test
for integration checks. Never add the vendor wheel or compiled assets to Git.

## Dependency updates

Use uv 0.14.0 from the full source tree. Keep runtime and exporter pins in
`pyproject.toml`, including CPU index mappings. Keep shared development pins
and role-specific additions in `tools/requirements/`. The Pi and AOT locks
target Linux aarch64 and x86-64 respectively. CMake also checks the exact
shared SDK build. Review upstream notices for new packages and bundled code.

```bash
# Resolve changed requirements while retaining compatible pins.
bash tools/update_locks.sh
# To refresh all permitted stable dependencies in both locks instead:
bash tools/update_locks.sh --upgrade
# Verify without writing changes.
bash tools/update_locks.sh --check
python tools/check_dependencies.py
```

For a targeted DFC update on x86-64 use the original local wheel. The resolver
reads the wheel metadata and omits the SDK from the lock. Review the diff,
then use a new environment and run the adapter smoke test and both exports.

```bash
bash tools/update_locks.sh --dfc "$DFC_WHEEL" certifi urllib3
```

Run device checks only on locally reviewed code. See [release checks](docs/release.md)
for the opt-in variables, packaging checks and review checklist.
