<!--
SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
SPDX-License-Identifier: MIT
-->

# Hailo Dataflow Compiler adapter

This optional, independent package implements the ExecuTorch Hailo compiler
protocol for Hailo-8L. Obtain DFC 3.34.0 separately from the vendor under your
applicable terms. The MIT license covers the adapter code. The vendor SDK,
third-party packages, model weights and compiled networks have separate terms.

## Install with uv on Linux x86-64

Use a separate CPython 3.12 virtual environment for the compiler. The adapter
uses TensorFlow 2.18.0 with CUDA 12 libraries, ONNX 1.16.0 and NumPy 1.26.4.
The export environment uses PyTorch and its own versions of ONNX and NumPy.
This adapter requires a compatible NVIDIA driver, a visible CUDA GPU and at
least 1,024 calibration images. These are project requirements for this
configuration. Hailo's [optimization guide](https://github.com/hailo-ai/hailo_model_zoo/blob/3f19ede8673c0d050bca24ea02dd6606d52f816c/docs/OPTIMIZATION.rst#L49)
recommends a GPU and that dataset size.

From this directory, supply the original DFC wheel and an unused destination.
The script compares the wheel's SHA-256 with the digest pinned by this project, installs
the pinned packages and runs `uv pip check`. Installing the adapter wheel
alone does not install DFC or set up the compiler environment.

```bash
export AOT=/path/to/export-venv
export DFC="$HOME/.local/share/et-hailo/dfc-3.34"
bash bootstrap.sh /path/to/hailo_dataflow_compiler-3.34.0-py3-none-linux_x86_64.whl "$DFC"
export HAILO_HEF_COMPILER="$DFC/bin/executorch-hailo-dfc"
"$AOT/bin/executorch-hailo" check-compiler
```

Leave the export environment active. The adapter selects the GPU specified in
`CUDA_VISIBLE_DEVICES` and defaults to GPU 0. The check verifies the compiler
version, creates a Hailo-8L runner and runs a matrix multiplication on the GPU.
The exporter runs this check in a separate process before lowering. During
compilation, the adapter leaves GPU initialization and worker creation to DFC.
Use `check-compiler --verbose` locally to inspect failure diagnostics. Remove
paths, machine details and proprietary information before reporting issues.

## Compile

In the export environment pass `Build(Path("calibration.npy"), Path("work"))`
to `executorch_hailo.lowering.lower`. The exporter checks the static graph,
calibration data and ONNX output on four samples by default. Use an empty
working directory. Adapter 0.1.0 uses protocol 2 for the probe, request
and result. Its probe reports the minimum dataset size, endpoint layouts,
fixed optimization settings and dependency versions. The adapter checks
the target, settings, ONNX tensor names, dtypes and shapes, matches the
calibration dimensions and returns the logical tensor map in `streams.json`.
The adapter consumes the request, ONNX graph and at least 1024 preprocessed float32
NCHW images. It transposes them to NHWC without further normalization, uses
optimization level 2 and compression level 0 and writes `translated.har`,
`quantized.har`, `network.hef` and `streams.json`.

The adapter derives a proposed stream name from each translated output layer.
It matches the ONNX name in `original_names` and uses the layer's single input.
The adapter requires a one-to-one mapping and rejects extra output layers
before optimization. On the target, the delegate resolves the names in the
compiled HEF. Test each output on the target before relying on its order.
Model-specific postprocessing is out of scope.
Keep input data, logs and generated artifacts private.

## Public API references

The adapter follows [Hailo Model Zoo v2.19.0 for DFC 3.34.0](https://github.com/hailo-ai/hailo_model_zoo/blob/3f19ede8673c0d050bca24ea02dd6606d52f816c/README.rst#L75)
and Hailo's PointPillars example. The links pin the exact revisions showing
each SDK call, field and setting, starting with the
[`ClientRunner` import](https://github.com/hailo-ai/hailo_model_zoo/blob/3f19ede8673c0d050bca24ea02dd6606d52f816c/hailo_model_zoo/main_driver.py#L10).
Check these examples again before changing the SDK version. The file protocol,
stream validation, virtual environment and process isolation are choices of this
project.

| Operation | Official Hailo source |
| --- | --- |
| Construct `ClientRunner(hw_arch="hailo8l")` | [Runner construction](https://github.com/hailo-ai/hailo_model_zoo/blob/3f19ede8673c0d050bca24ea02dd6606d52f816c/hailo_model_zoo/main_driver.py#L207) and [Hailo-8L target](https://github.com/hailo-ai/hailo_model_zoo/blob/3f19ede8673c0d050bca24ea02dd6606d52f816c/docs/GETTING_STARTED.rst#L139-L143) |
| Call `translate_onnx_model` with the graph path, network name and named endpoints | [ONNX translation](https://github.com/hailo-ai/hailo_model_zoo/blob/3f19ede8673c0d050bca24ea02dd6606d52f816c/hailo_model_zoo/utils/parse_utils.py#L43-L63) |
| Read `get_hn()` and match output layers using `layers`, `type`, `original_names` and `input` | [Network access](https://github.com/hailo-ai/hailo_model_zoo/blob/3f19ede8673c0d050bca24ea02dd6606d52f816c/hailo_model_zoo/core/hn_editor/layer_splitter.py#L21) and [output layer fields](https://github.com/hailo-ai/hailo_model_zoo/blob/3f19ede8673c0d050bca24ea02dd6606d52f816c/hailo_model_zoo/core/hn_editor/layer_splitter.py#L194-L215) |
| Pass a string to `load_model_script` with `model_optimization_flavor(optimization_level=2, compression_level=0)` | [Script loading](https://github.com/hailo-ai/hailo_model_zoo/blob/3f19ede8673c0d050bca24ea02dd6606d52f816c/hailo_model_zoo/core/main_utils.py#L307) and [optimization settings](https://github.com/hailo-ai/hailo_model_zoo/blob/3f19ede8673c0d050bca24ea02dd6606d52f816c/hailo_model_zoo/cfg/alls/generic/scdepthv3.alls#L3) |
| Pass an NHWC NumPy calibration array to `optimize` and save intermediate networks with `save_har` | [Hailo's calibration example](https://github.com/hailo-ai/Hailo-Application-Code-Examples/blob/7b850e0444a142ada88443d675e3c3ddda18bd74/compilation/pointpillars/Hailo_PointPillars_POC.ipynb#L606-L659), [translated HAR](https://github.com/hailo-ai/hailo_model_zoo/blob/3f19ede8673c0d050bca24ea02dd6606d52f816c/hailo_model_zoo/core/main_utils.py#L151) and [optimized HAR](https://github.com/hailo-ai/hailo_model_zoo/blob/3f19ede8673c0d050bca24ea02dd6606d52f816c/hailo_model_zoo/core/main_utils.py#L356-L359) |
| Obtain HEF bytes with `compile()` | [Compilation](https://github.com/hailo-ai/hailo_model_zoo/blob/3f19ede8673c0d050bca24ea02dd6606d52f816c/hailo_model_zoo/core/main_utils.py#L619-L624) |

The launcher sets no Hailo-specific environment variables. It locates the
virtual environment's [CUDA libraries and ptxas](https://www.tensorflow.org/install/pip)
via [PATH and LD_LIBRARY_PATH](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#environment-setup)
and preserves [CUDA_VISIBLE_DEVICES](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-visible-devices).
Only the diagnostic process uses TensorFlow's [GPU discovery, memory growth
and device placement](https://www.tensorflow.org/guide/gpu).
The references document usage only. Review the agreements that apply to your
SDK and hardware, including the [Hailo EULA](https://hailo.ai/terms-and-conditions/terms-of-use/end-user-license-agreement/)
and [terms of sale](https://hailo.ai/terms-and-conditions/terms-and-conditions-of-sale/), as applicable.

## Verify

Run the following commands from the adapter source directory. The unit tests
use synthetic data. The smoke test needs the installed compiler and a GPU.
It exports a small CNN and checks that the HEF is embedded once in the PTE.
Add `--verbose` to the smoke test only in a private terminal to see the end of
the compiler log on failure.

```bash
"$DFC/bin/python" -m unittest discover -s tests
"$AOT/bin/python" tests/smoke.py
"$AOT/bin/python" tests/smoke.py --hybrid
```


The hybrid check compiles two CNN regions and inserts CPU `tanh` operations.
It checks XNNPACK delegation, every intermediate calibration sample and
both embedded HEFs. The private temporary work directory is removed on exit.
