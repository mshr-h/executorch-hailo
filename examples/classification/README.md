<!--
SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
SPDX-License-Identifier: MIT
-->

# Image classification

Supply a [compatible HEF or PTE and image](ASSETS.md). Run from the full
repository root after the [Pi source build](../../README.md#quick-start-on-the-pi)
with the environment active. If you already have a PTE, set
`MODEL=/path/to/model.pte` and skip packing.

If you start with a HEF, choose a new output path under `$WORK` and pack it once.

```bash
MODEL="$WORK/classifier.pte"
executorch-hailo pack "$HEF" "$MODEL" --hailort-python "$HAILORT_PYTHON"
```

Run either client with the selected PTE.

```bash
uv pip install -r examples/classification/requirements.txt
python -m examples.classification --model "$MODEL" --image photo.jpg --preprocess resnet18

cmake -S . -B "$WORK/build-pi" -DBUILD_CLASSIFICATION=ON
cmake --build "$WORK/build-pi" --parallel 2
cmake --install "$WORK/build-pi"
hailo-classify --model "$MODEL" --image photo.jpg --preprocess resnet18
```

The Python client uses Pillow. The C++ client uses the included stb_image header
and needs no Python interpreter. Both accept JPEG or PNG images and limit each
side to 16384 pixels. The Python client also enforces Pillow's total pixel
limit, which can reject an image even when both sides fit.
Both clients convert to RGB, preserve the aspect ratio while resizing
with bilinear interpolation, take the central 224×224 crop and send contiguous
float32 NCHW tensors. Choose a preset based on what the HEF
expects. The program cannot infer the training preprocessing from tensor shapes.

| `--preprocess` | Short edge | Pixel conversion |
| --- | ---: | --- |
| `resnet18` | 256 | ImageNet normalization |
| `mobilenet_v2` | 232 | ImageNet normalization |
| `rgb255` | 256 | Keep 0–255 values for HEFs with built-in normalization |

ImageNet normalization rounds resized values to bytes, scales to 0–1, subtracts
RGB means (0.485, 0.456, 0.406) and divides by (0.229, 0.224, 0.225). JPEG
decoders can produce small differences. Use 8-bit RGB PNG for exact client
comparisons. Both clients take the high byte of 16-bit grayscale PNG samples.

Repeat `--image` once per batch element. Each client applies softmax to the
single `[batch, classes]` output and prints up to five zero-based IDs and
probabilities. Add `--labels labels.txt` for names in output order. Supply a
UTF-8 text file with one line per class, using LF or CRLF line endings.

## Export

Run these commands from the repository root on Linux x86-64. Export `WORK` as
an external work directory. Supply the [local checkpoints](ASSETS.md) and
follow the [adapter setup](../../compilers/dfc/README.md) for the separate
compiler environment. The AOT environment includes Torchvision and Pillow.
Use it for the export commands.

```bash
bash tools/bootstrap.sh aot "$WORK"
export AOT="$WORK/aot"
export HAILO_HEF_COMPILER=/path/to/dfc-venv/bin/executorch-hailo-dfc
"$AOT/bin/executorch-hailo" check-compiler
```

Prepare at least 1024 representative images per model. Put the JPEGs and PNGs
in `$WORK/images` and run the following with the AOT Python. Use the client's
`preprocess` function for both calibration and held-out evaluation images.
It uses four bilinear samples per pixel and rounds the crop origin down.
Torchvision's default antialiasing and crop rounding can change the logits.

```python
import os
from pathlib import Path

import numpy as np
from examples.classification import preprocess

work = Path(os.environ["WORK"])
images = sorted(
    p for p in (work / "images").rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)
if len(images) < 1024:
    raise ValueError("Supply at least 1024 calibration images")
for name in ("resnet18", "mobilenet_v2"):
    data = np.lib.format.open_memmap(work / f"{name}.npy", "w+", np.float32, (1024, 3, 224, 224))
    for i, path in enumerate(images[:1024]):
        data[i] = preprocess(path, name).numpy()
    data.flush()
```

Preview Edge regions with `--weights PATH --dry-run` before preparing data.
For compilation, `--cache-dir PATH` enables private HEF reuse. Pass
`--page-size 4096` only for a matching target. Whole-graph delegation is
the default. To try [partial delegation](../../docs/backend.md#partition-planning),
pass `--fallback xnnpack` or `--fallback portable` with optional
`--min-partition-ops N` and `--max-transfer-bytes N`. The C++ classifier
links the XNNPACK backend and CPU kernels for both options.

Choose an empty output directory for each model. Both exports use batch one.
A fresh whole-graph build contains `model.pte`, `network.hef`, the ONNX graph,
compiler logs and intermediate files. The exporter records the ATen and ONNX
checks against the untouched Edge graph in `validation.json`. Pass
`--validation-samples N` to change the default of four calibration samples.
Only `model.pte` is required for inference on the Pi. See the
[output comparison](../../docs/release.md#classifier-output-check) to validate
the PTE against its exact HEF on held-out inputs.

```bash
"$AOT/bin/python" -m examples.classification.export resnet18 \
  --weights /path/to/resnet18-f37072fd.pth --calibration "$WORK/resnet18.npy" --output "$WORK/resnet18"
"$AOT/bin/python" -m examples.classification.export mobilenet_v2 \
  --weights /path/to/mobilenet_v2-7ebf99e0.pth --calibration "$WORK/mobilenet_v2.npy" --output "$WORK/mobilenet_v2"
```
