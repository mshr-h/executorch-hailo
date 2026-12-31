<!--
SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
SPDX-License-Identifier: MIT
-->

# Run a single tensor

Start in the repository root with the [Pi environment](../../README.md) active.
Supply your own compatible single-input HEF and preprocessed float32 tensor.
The C++ client runs one HEF with the Hailo delegate alone. For CPU regions
and XNNPACK, see the [classification client](../classification/README.md).
This example downloads nothing. A raw tensor contains the full batch in native
byte order, without headers or padding.

```bash
executorch-hailo pack "$HEF" "$WORK/minimal.pte" --hailort-python "$HAILORT_PYTHON"
python -c 'import numpy as np, sys; np.zeros((1,3,224,224), np.float32).tofile(sys.argv[1])' "$WORK/input.f32"
python examples/minimal/run.py "$WORK/minimal.pte" "$WORK/input.f32"

cmake -S . -B "$WORK/build-pi" -DBUILD_MINIMAL=ON
cmake --build "$WORK/build-pi" --parallel 2
cmake --install "$WORK/build-pi"
hailo-minimal "$WORK/minimal.pte" "$WORK/input.f32"
```

Change the synthetic input shape to match your model. Both clients check the
byte count and print each output shape. For NumPy files or multiple inputs
use the [core CLI](../../docs/backend.md). The C++ client needs the runtime
libraries on the loader path and runs without a Python interpreter.
