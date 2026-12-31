<!--
SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
SPDX-License-Identifier: MIT
-->

# Third-party notices

## Core

The original project code is under the [MIT license](LICENSE). The Python
wheel and core source distribution include no SDK, vendored example header,
model or data. The following projects are obtained separately.

- [ExecuTorch 1.7.0](https://github.com/pytorch/executorch/blob/v1.7.0/LICENSE)
  supplies the shared runtime and development interfaces under its BSD license.
  The official CPU wheels include native libraries. Review the notices for
  those libraries and the [PyTorch](https://github.com/pytorch/pytorch/blob/v2.16.0/LICENSE)
  and [torchao](https://github.com/pytorch/ao/blob/v0.18.0/LICENSE) wheels.
- The x86-64 ExecuTorch installation also pulls in
  [coremltools](https://github.com/apple/coremltools/blob/9.0/LICENSE.txt)
  and [scikit-learn](https://pypi.org/project/scikit-learn/1.10.0/).
  The classification exporter uses [Torchvision](https://github.com/pytorch/vision/blob/v0.29.2/LICENSE).
  These dependencies are installed separately and carry their own notices.
- [HailoRT 4.24.0](https://github.com/hailo-ai/hailort/blob/v4.24.0/README.md#licenses)
  identifies libhailort and pyhailort as MIT-licensed. Obtain the driver,
  firmware, runtime and any development tools from their providers.
- The native delegate links the system [OpenSSL 3 libcrypto](https://github.com/openssl/openssl/blob/openssl-3.5.5/LICENSE.txt)
  for SHA-256. The runtime wheel includes the delegate and its CMake files.
  Obtain libcrypto, HailoRT, the shared ExecuTorch runtime and their notices
  separately. No SDK or third-party shared library is bundled.
- Python dependencies are declared in `pyproject.toml` with development pins in
  `tools/*.lock`. Their licenses and notices accompany the corresponding upstream
  packages. If you redistribute an environment, review all installed components.

## Optional compiler package

`compilers/dfc` contains an independently packaged MIT adapter. The
[Hailo Dataflow Compiler](https://hailo.ai/developer-zone/software-downloads/)
is supplied separately by the user. Its wheel, the CUDA libraries, TensorFlow
and other dependencies are excluded from the source and binary packages.
The adapter's license covers its own code. In the full repository, see
`compilers/dfc/README.md` for the official Hailo examples used to verify each
SDK call and compiler setting. Review applicable SDK terms,
including any [Hailo end-user agreement](https://hailo.ai/terms-and-conditions/terms-of-use/end-user-license-agreement/),
and the licenses of the separately installed packages before use or redistribution.
The exporter uses user-supplied checkpoints.

## Example headers in the full repository

| File | Upstream source and revision | License and installed notice |
| --- | --- | --- |
| `examples/classification/third_party/stb_image.h` | [stb_image 2.30](https://github.com/ggml-org/llama.cpp/blob/620d2225cc436ab0b001e3200e590e3b286ef9ab/vendor/stb/stb_image.h), unmodified | MIT alternative, © 2017 Sean Barrett. See the adjacent LICENSE and `stb_image/LICENSE` in the installation. |
| `examples/whisper/third_party/pocketfft_hdronly.h` | [PocketFFT](https://github.com/mreineck/pocketfft/blob/8187407446316c3d16f15e5395dabd4b22f4fec7/pocketfft_hdronly.h), unmodified | BSD-3-Clause. See the full copyright list, conditions and disclaimer in the adjacent LICENSE and `pocketfft/LICENSE` in the installation. |

CMake installs the notices for selected components under
`share/executorch-hailo`. Keep the corresponding notices with redistributed
example binaries. The release check verifies the exact headers and notices.

## External assets

The classification and Whisper directories each contain an `ASSETS.md` with
input requirements and provenance. Model weights, HEFs, converted programs,
labels and user data are separate from this project's MIT license. Check
applicable terms before downloading, converting or sharing them. Brand and
product names are used to identify compatible software and hardware.
