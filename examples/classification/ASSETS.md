<!--
SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
SPDX-License-Identifier: MIT
-->

# User-supplied inputs

No assets are bundled or fetched by this example.

| Input | Source and handling |
| --- | --- |
| Classifier | Provide a Hailo-8L HEF or a PTE packed from one. The presets target the preprocessing conventions of [ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) and [MobileNetV2 V2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html). |
| Image | Use your own JPEG or PNG. The image stays local. |
| Class labels | Optionally supply a UTF-8 file with one line per class, in the exact output order of your model. |

## Optional Torchvision export

Before downloading, using or converting a checkpoint, review the
[model-specific terms](https://docs.pytorch.org/vision/stable/models.html)
and any conditions associated with the training data. Obtain the checkpoint
separately. The exporter verifies these SHA-256
digests before loading the file with `weights_only=True`. Use
[Torchvision 0.29.2](https://github.com/pytorch/vision/tree/v0.29.2)
with the CPU build of PyTorch. The presets use the short edge and normalization
of the weight enums below. Follow the [export instructions](README.md#export)
to use the same resize and crop in calibration and inference.

| Torchvision checkpoint | SHA-256 |
| --- | --- |
| [ResNet18_Weights.IMAGENET1K_V1](https://download.pytorch.org/models/resnet18-f37072fd.pth) | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
| [MobileNet_V2_Weights.IMAGENET1K_V2](https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth) | `7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f` |

Use images you have permission to process. Keep calibration and evaluation
images disjoint. Supply the corresponding calibration array for each model.

Record source, version, checksum and applicable permissions for your own files.
Check any additional terms from the HEF provider before sharing a derivative.
A PTE embeds the HEF. Keep generated PTEs and source inputs outside Git.
