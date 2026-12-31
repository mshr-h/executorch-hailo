<!--
SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
SPDX-License-Identifier: MIT
-->

# ExecuTorch delegate for Hailo-8L

[![CI](https://img.shields.io/github/actions/workflow/status/mshr-h/executorch-hailo/checks.yml?branch=main&event=push&label=CI)](https://github.com/mshr-h/executorch-hailo/actions/workflows/checks.yml)
[![Release](https://img.shields.io/github/v/release/mshr-h/executorch-hailo?label=Release)](https://github.com/mshr-h/executorch-hailo/releases/latest)
[![License](https://img.shields.io/github/license/mshr-h/executorch-hailo?label=License&color=blue)](LICENSE)

Run a Hailo executable (HEF) inside an ExecuTorch program (PTE) on a Raspberry Pi 5.
The PTE contains the network. Copy it to a target with the matching native runtime
and run it offline from Python or C++. The C++ client runs without Python.

This is an independent project, unaffiliated with Hailo, PyTorch or their owners.

| Starting point | Where to start |
| --- | --- |
| A Hailo-8L HEF and a tensor | [Pack and run on the Pi](#quick-start-on-the-pi) |
| A PTE and an image | [Classify a JPEG or PNG](examples/classification/README.md) |
| A PyTorch image classifier | [Export ResNet-18 or MobileNetV2](examples/classification/README.md#export) with the [optional DFC adapter](compilers/dfc/README.md) |
| A speech recording | [Transcribe with Whisper Base or Tiny](examples/whisper/README.md) using a Hailo or CPU encoder and a CPU decoder |
| A C++ application | [Link the installed delegate](docs/backend.md#native-consumer) or build the [minimal client](examples/minimal/README.md) |

## Requirements

| Component | Configuration |
| --- | --- |
| Inference | Linux aarch64, Raspberry Pi 5, Hailo-8L, HailoRT 4.24.0 with matching driver and firmware, OpenSSL 3 (libcrypto) |
| ExecuTorch | [Official CPU wheel](https://download.pytorch.org/whl/cpu/executorch/) `1.7.0+cpu` with the shared SDK and XNNPACK |
| Build | CPython 3.12, PyTorch 2.16.0 CPU, [uv](https://docs.astral.sh/uv/) 0.14.0, Make, C++17, CMake 3.28+, HailoRT and OpenSSL 3 development files |
| Optional DFC export | Linux x86-64, DFC 3.34.0, NVIDIA GPU and a separate compiler environment |

The setup script installs the SDK and CMake with uv and builds the delegate
locally. No ExecuTorch checkout is required. The delegate uses experimental
scratch memory APIs. Export and run with the same SDK build.

**Supported release** — Use core and native runtime 0.1.0 (C ABI 2),
Hailo delegate metadata v2 and the optional DFC adapter 0.1.0 (protocol 2).
Install matching builds together.
Use [transfer options and profiling](docs/backend.md#transfers-and-profiling)
to tune a PTE for a known target page size.

## Quick start on the Pi

Install HailoRT and the OpenSSL 3 development package (`libssl-dev` on Debian or Ubuntu).
Check that `hailortcli scan` lists the
device. Locate a Python interpreter with the HailoRT bindings (`hailo_platform`).
It can be in a separate environment. Start at the source root and set the two
input paths below. Check that `parse-hef` reports `HAILO8L` before packing.
Keep generated files outside the checkout.

```bash
export WORK="$HOME/.cache/et-hailo"
export HAILORT_PYTHON=/path/to/hailort-venv/bin/python
export HEF=/path/to/classifier.hef

bash tools/bootstrap.sh pi "$WORK"
source "$WORK/pi/bin/activate"
executorch-hailo doctor --device
hailortcli parse-hef "$HEF"
executorch-hailo pack "$HEF" "$WORK/model.pte" --hailort-python "$HAILORT_PYTHON"
```

For a classifier with a single RGB input of 224 × 224 pixels, run a synthetic
batch of one and inspect the output shapes. Adjust the input shape for your HEF.

```bash
python -c 'import numpy as np, sys; np.save(sys.argv[1], np.zeros((1,3,224,224), np.float32))' "$WORK/input.npy"
executorch-hailo run "$WORK/model.pte" "$WORK/input.npy" "$WORK/outputs.npz"
python -c 'import numpy as np, sys; print([x.shape for x in np.load(sys.argv[1]).values()])' "$WORK/outputs.npz"
```

Use `executorch-hailo inspect "$WORK/model.pte"` to check metadata and the
embedded HEF digest offline on either host. The CLI expects contiguous arrays
with the complete batch, float32 by default or uint8 for raw streams. The model
determines preprocessing. The delegate accepts one network group and fixed
batches of 1–63 within device and memory limits. See the [backend guide](docs/backend.md)
for Python, rebatching, tensor layouts and multiple inputs.

## Export from PyTorch

The exporter defaults to a whole static image graph with one contiguous NCHW
input and batch one. [Plan partial delegation](docs/backend.md#partition-planning) with
`executorch-hailo dry-run model.pt2` before opting into XNNPACK or portable
CPU regions. Compilation failures remain explicit. Use a private cache to
reuse a validated HEF when compiling the same partition again.

```text
nn.Module → torch.export → ExecuTorch lowering → ONNX → DFC adapter → HEF → PTE
```

Supply your own DFC wheel, checkpoint and calibration images. The exporter
checks the rewritten ATen graph and ONNX against the original Edge graph on
four samples by default. It checks the returned HEF
against the adapter's digest and checks that the declared output mapping is
complete and unique. The delegate looks up the actual HEF streams when it
loads the method on the target. See the [compiler protocol](docs/backend.md#optional-compiler-adapter).

## What to install

- The full source tree includes the examples, optional compiler adapter,
  development tools and tests. The default CMake build selects only the delegate.
- The [core package](docs/package.md) ships Python code in the wheel. Its source
  distribution also contains the C++ delegate, build tools and core tests.
- An optional [native runtime wheel](docs/backend.md#install-from-local-wheels)
  provides the Linux aarch64 delegate, C API and CMake package. Build it locally
  using the [release guide](docs/release.md#native-runtime-wheel).
- The [DFC package](compilers/dfc/README.md) has its own environment and
  dependency lock. Existing HEFs can be packed and run without DFC.

## Licensing and contributions

The project's own code is available under the [MIT license](LICENSE). Keep
[third-party notices](THIRD_PARTY.md) with the corresponding components.
SDKs, compiled networks, weights, labels and datasets are supplied separately.
Review the [classification](examples/classification/ASSETS.md) and
[Whisper](examples/whisper/ASSETS.md) asset instructions before using them.

See [Contributing](CONTRIBUTING.md) for local checks and [Security](SECURITY.md)
for reporting issues privately.
