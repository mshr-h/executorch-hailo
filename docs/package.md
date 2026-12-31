<!--
SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
SPDX-License-Identifier: MIT
-->

# executorch-hailo

Pack a Hailo-8L executable (HEF) inside an ExecuTorch program (PTE) and
run it on a Raspberry Pi 5. This independent integration is unaffiliated with
Hailo, PyTorch or their owners.

The wheel supplies the Python package and the `executorch-hailo` CLI.
Inference also requires the native delegate, HailoRT 4.24.0, OpenSSL 3 and the shared
[ExecuTorch CPU wheel](https://download.pytorch.org/whl/cpu/executorch/)
(`1.7.0+cpu`). Use CPython 3.12, PyTorch 2.16.0 CPU and torchao 0.18.0 CPU.

## Install from the core source distribution

Install Make, a C++17 toolchain, [uv](https://docs.astral.sh/uv/) 0.14.0 and
development files for HailoRT and OpenSSL 3. From the unpacked source root, install the official
SDK and build the delegate in a fresh work directory outside the source tree.

```bash
export WORK="$HOME/.cache/et-hailo"
bash tools/bootstrap.sh pi "$WORK"
source "$WORK/pi/bin/activate"
executorch-hailo --help
```

With local 0.1.0 core and runtime wheels on Linux aarch64, use
`bash tools/bootstrap.sh pi "$WORK" /path/to/wheels` in a fresh work directory.
This skips C++ compilation. HailoRT 4.24.0 and libcrypto.so.3 remain system
dependencies. Run `executorch-hailo doctor --device` after activation.

If the matching SDK and delegate are already installed, install the core wheel
in that environment with `uv pip install /path/to/package.whl`. For packing,
supply an interpreter with the HailoRT Python bindings and a Hailo-8L HEF.
Keep `hailortcli` on `PATH` to check the architecture during packing.
For inference, supply
a contiguous NumPy array matching the program's shape and dtype. The default
is float32. See the backend guide for raw uint8 and profiling options.

```bash
executorch-hailo pack model.hef model.pte --hailort-python /path/to/hailort-venv/bin/python
executorch-hailo inspect model.pte
executorch-hailo run model.pte input.npy outputs.npz
```

Use core and runtime 0.1.0 (C ABI 2) together with Hailo metadata v2.
The source distribution includes `docs/backend.md`, `SECURITY.md`, the MIT
license and third-party notices. The full repository also offers examples
and a separately packaged compiler adapter. Obtain SDKs and models separately.
A PTE includes the HEF, so check the model's terms before sharing it.
