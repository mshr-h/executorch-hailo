<!--
SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
SPDX-License-Identifier: MIT
-->

# Using the backend

## Install

Choose a role for [bootstrap.sh](../tools/bootstrap.sh) and a work directory
outside the checkout. The script uses uv, the PyTorch CPU index and the pinned
requirements in `tools/pi.lock` or `tools/aot.lock`. On memory-constrained hosts
set `CMAKE_BUILD_PARALLEL_LEVEL=2`. For a Pi source build, install the
HailoRT 4.24.0 and OpenSSL 3 development files, including `openssl/sha.h`
and shared libcrypto. The host and CPU-only roles need neither library.

| Command | Host | Result |
| --- | --- | --- |
| `bash tools/bootstrap.sh pi "$WORK"` | Pi with HailoRT | Full SDK with XNNPACK, native delegate and Python CLI |
| `bash tools/bootstrap.sh aot "$WORK"` | x86-64 Linux | CPU SDK, Torchvision and ONNX export without a native delegate |
| `bash tools/bootstrap.sh cpu "$WORK"` | Pi, full repository | XNNPACK and Whisper kernels without HailoRT |

Activate the environment with `source "$WORK/pi/bin/activate"`, substituting
the selected role for `pi`. For the optional DFC adapter, use a separate
environment from the one that runs PyTorch.

The SDK comes from the PyTorch CPU index. The three roles use
`executorch==1.7.0+cpu`, `torch==2.16.0+cpu` and `torchao==0.18.0+cpu`.
The AOT lock adds Torchvision 0.29.2 CPU and the ONNX exporter. The full
x86-64 SDK also requires coremltools and scikit-learn. DFC installs its own
ONNX and NumPy versions. Keep those environments separate.

If you already have the matching SDK installed in an active uv environment,
install Python and C++ components separately.

```bash
uv pip install .
export SDK=$(python -c 'import executorch.version as v; from pathlib import Path; print(Path(v.__file__).parent)')
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$SDK" -DCMAKE_INSTALL_PREFIX="$VIRTUAL_ENV" -DBUILD_TESTING=ON
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
cmake --install build
```

For a C++ build alone pass the SDK prefix and an install prefix directly.
Append a nonstandard HailoRT prefix to `CMAKE_PREFIX_PATH` using a semicolon.
When installing outside the environment, include the SDK and delegate library
directories in your runtime loader configuration, for example
`export LD_LIBRARY_PATH="$SDK/lib:$PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"`.
Use a shared runtime to keep one backend registry in the process.

In the full repository add `-DBUILD_MINIMAL=ON`, `-DBUILD_CLASSIFICATION=ON`
or `-DBUILD_WHISPER=ON` when configuring. `-DBUILD_EXAMPLES=ON` sets all
three defaults for a fresh build directory. Use separate build directories for
different SDKs and component selections.

## Install from local wheels

On a matching Linux aarch64 Pi, put the core and native runtime wheels for
0.1.0 together. Start from the source ZIP or core sdist with uv available.
HailoRT 4.24.0, its driver and firmware, and `libcrypto.so.3` come from the system.

```bash
export WORK="$(mktemp -d)"
bash tools/bootstrap.sh pi "$WORK" /path/to/wheels
source "$WORK/pi/bin/activate"
executorch-hailo doctor
executorch-hailo doctor --device
```

The script installs pinned CPU dependencies and reinstalls both 0.1.0 wheels
from the specified directory, skipping the C++ build. Keep only the matching
core and runtime wheels there.
Use separate environments for CMake installs and runtime wheels to keep
ownership of the installed files unambiguous. The runtime wheel installs
`lib/libexecutorch_hailo.so`, the C header and CMake config under the virtual
environment prefix. It excludes example binaries and Whisper kernels.
Use the source build for the example build commands in this repository.

## Diagnostics

- `executorch-hailo doctor` loads the native delegate and checks registration,
  project version, ABI 2, ExecuTorch and HailoRT. Add `--device` to scan for a
  device. A failed check returns a nonzero exit status. Use `check-compiler`
  for the separate AOT host.
- `executorch-hailo inspect model.pte` lists Hailo methods, shapes, layouts,
  types, delegate indices, HEF sizes and planned transfer scratch per call.
  Its port lists follow the delegate call. A method can return those outputs
  in a different order. The `target` field is the architecture required
  by the PTE. Check the original HEF with `hailortcli parse-hef model.hef`.
  `inspect` checks the PTE identifier, metadata and HEF digests, tensor types, static shapes,
  dimension order and scratch sizes offline. It skips HEF parsing and
  graph execution. Add `--verbose` to include HEF hashes
  and stream names. The Python API is `executorch_hailo.lowering.inspect_pte(path)`.
- The default JSON omits local paths. Verbose diagnostics, third-party warnings
  on stderr and native logs may include local details. Keep them private.
- For incompatible metadata, run `pack` on the original HEF or repeat the
  export for a multi-method program. Use matching core and runtime versions.

The little-endian header is `ETHL`, one byte each for version (2), target
(1 for Hailo-8L), batch, input count and output count, followed by the
32-byte HEF SHA-256 and a one-byte base-2 exponent for the maximum supported
page size (12, 14 or 16). Inputs precede outputs. Each port contains four
bytes for layout, dtype, rank and name length, a uint16 class count, uint32
dimensions including batch, then the ASCII stream name. Layout IDs 1–6 mean
NCHW, NC, FCR (host BHWC), NMS boxes, NMS counts and NHWC. Type IDs 1–3 mean
float32, int64 and uint8. All raw image ports must use uint8 together.
The count tensor shares the NMS binding. An unnamed image input or NMS output
selects the sole stream on that side. A final SHA-256 covers all preceding
metadata. The HEF stays in named data under `hailo.hef.<lowercase hex digest>`.
The loader validates both checksums before creating a device session.
Use only trusted PTEs and trusted adapters.

## Input and output contract

The HEF must target Hailo-8L and expose a single network group.
`pack` and `Hef.inspect` check for `HAILO8L` using `hailortcli parse-hef`
when the tool is on `PATH`. Without it, they warn and leave architecture
validation to the native delegate. The delegate checks the embedded HEF
at initialization, including for manually declared ports.

A `Stream` describes one frame with a leading dimension of one. `from_hef`
substitutes the PTE batch size. The caller handles normalization and image
decoding. Input and output addresses must satisfy the element type's natural
alignment (4 bytes for float32, 8 for int64, 1 for uint8). Page alignment is
only required for direct transfers.

| HEF port type | ExecuTorch tensor convention |
| --- | --- |
| One NHWC image input | Contiguous float32 NCHW by default, optional float32 NHWC |
| Image HEF packed with `--input-layout nhwc --quantized` | Raw uint8 NHWC input, raw uint8 NHWC or NC outputs |
| NC and NHWC outputs | Contiguous float32 NC and NCHW, one tensor per output |
| Named FCR or mixed FCR and NHWC ports | Contiguous float32 BHWC, one tensor per port |
| Single class-wise NMS output | Float32 boxes `[B, K, 6]` and int64 counts `[B]` |

For named FCR networks automatic inspection sorts inputs by name and uses the
HEF's sorted output names. Supply `FcrHef(path, inputs, outputs)` with ordered
tuples of `Stream` objects to choose a different order. For image networks,
inspection uses the output vstream order. NMS keeps the top K rows globally,
where K is the per-class capacity. Each row is `x1, y1, x2, y2, score, class_id`
in input pixels. Ties keep packet order, unused rows are zero and a candidate
may appear in multiple classes. Thresholds are part of the supplied model.

## Python

```python
import os
from pathlib import Path

import torch
from executorch_hailo import register
from executorch_hailo.lowering import Hef, from_hef

network = Hef.inspect(Path("model.hef"), python=os.environ["HAILORT_PYTHON"])
pte = from_hef(network, batch_size=1)
Path("model.pte").write_bytes(pte.buffer)

runtime = register()
program = runtime.load_program(
    Path("model.pte"), backend_options={"HailoDelegate": {"timeout_ms": 10000}}
)
shape = program.metadata("forward").input_tensor_meta(0).sizes()
method = program.load_method("forward")
outputs = method.execute([torch.zeros(tuple(shape), dtype=torch.float32)])
```

For manual packing, pass matching metadata such as
`Hef(Path("model.hef"), (1, 3, 224, 224), (Stream("net/logits", (1, 1000)),))`
from `executorch_hailo.lowering`. Use the actual HEF stream name. This bypasses
Python HailoRT inspection. The delegate checks shapes and layouts on the target.

`export_hef(network)` returns a `torch.export.ExportedProgram` for composition.
Use `HailoPartitioner(network)` on that method with
`to_edge_transform_and_lower`. Use the same port declarations, stream order,
input layout and quantization for both calls. Lowering checks the declared
ports and the graph tensors before embedding the HEF. It binds named streams
to the actual marker arguments and output indices, including permutations of
equal-shaped tensors. Bind each input and output port exactly once at the HEF
marker. Both NMS outputs share one binding. Custom Edge passes must keep the
detections `getitem` before the count `getitem` in the graph. The enclosing
method may still return the count first, repeat a result or return an input.
Such methods cannot be [rebatched](#batch-and-multiple-inputs).
The HEF marker has no eager implementation.
The standard `lower` path uses `MemoryPlanningPass(alloc_graph_input=False)`.
The original input stays alive during execution. The delegate uses page-aligned
ExecuTorch scratch storage for transfers and layout conversion.

## Transfers and profiling

Choose the page size on the **target** with `getconf PAGESIZE`. The default
65536 is portable across the supported page sizes. For a 4096-byte target,
pass `page_size=4096` to `lower`, `from_hef` or `rebatch`. Rebatch preserves
the original value unless overridden. Loading on a larger page size fails.
Scratch per stream is one alignment page plus the batch size times one
frame rounded up to a whole page. Inspect reports this reservation even if
a particular execution bypasses the scratch buffer. Arena regions can overlap
between calls. Summing per-call reservations does not give peak memory use.

```bash
executorch-hailo rebatch classifier.pte compact.pte --batch-size 1 --page-size 4096
executorch-hailo pack image.hef hwc.pte --hailort-python "$HAILORT_PYTHON" \
  --input-layout nhwc --page-size 4096
executorch-hailo run hwc.pte float-nhwc.npy outputs.npz --profile
```

For precompiled image HEFs, `input_layout="nhwc"` skips the input transpose.
Add `quantized=True` (CLI `--quantized`) only for ordinary all-UINT8 HEFs.
Automatic inspection checks every input and output before packing raw
data. A UINT16 stream rules out this option, but the default float32 path
can still use HailoRT conversion. For manually declared ports the delegate
verifies the actual HEF formats when it loads the method.
Supply the HEF's quantized codes, including its scale and zero point. The
caller also owns dequantization. Arbitrary RGB bytes may be wrong for a
network trained on normalized images. Automatic raw I/O excludes NMS and
named FCR networks. The classification example expects float32 NCHW.

The delegate borrows compatible tensor memory when both its address and
the size of **each** frame are page-aligned. It rechecks pointers on every
call. Otherwise it copies through planned scratch, converting layouts when
necessary. HailoRT may still perform internal copies. Disable borrowing with
`--no-direct-io` or integer backend option `{"HailoDelegate": {"direct_io": 0}}`.
Keep buffers alive and unmodified until synchronous execution returns.

```python
from executorch_hailo import profile

# Use the loaded method and an input tensor matching its signature.
for _ in range(5):
    method.execute([image])
with profile() as counters:
    for _ in range(100):
        method.execute([image])
print(counters)
```

C++ clients bracket the same interval with `et_hailo_profile_begin()` and
`et_hailo_profile_end(&stats)` using `et_hailo_profile stats{}`. Both
return zero on success. One interval can be active per calling thread.
Only successful Hailo calls contribute. `calls` and `frames` count each
partition separately. `input_ns` includes binding and packing, `inference_ns`
covers HailoRT submission and wait, and `output_ns` covers unpacking. These
are host timings. CPU operators, registration, method loading and Python
dispatch fall outside them. The byte counters measure stream payloads and
the subsets borrowed directly. The CLI profiles one call including any
first-execution costs. Use a warmed loop for comparisons.

## Batch and multiple inputs

```bash
executorch-hailo rebatch model.pte batch4.pte --batch-size 4
executorch-hailo run batch4.pte batch4.npy result.npz
executorch-hailo run multi.pte first.npy result.npz --input second.npy
```

Pack directly with `--batch-size` or rebatch a standalone single-call
`forward` PTE. Rebatching verifies the embedded HEF digest and uses the stored
port metadata, including NMS classes and capacity. It works without HailoRT.
The method must take the delegate inputs in order and return each output
exactly once. Rebatching preserves the method's order for named streams and
its input and output container metadata. `Method.execute` still uses flat lists.
NMS methods must return detections followed by the count.
Multi-method programs must be exported again. Inputs must match the fixed batch
and order exactly. The CLI writes `arr_0`, `arr_1` and so on in method output order.
Each port is limited to 2^28 elements across the batch (256 MiB for raw
uint8). A stream must also fit within 1 GiB including frame alignment.
Device capacity can impose lower limits.

`run` appends `.npz` if the destination lacks that suffix. The CLI rejects
a destination that refers to the PTE or any input array, including through
a hard link or symlink. `pack` and `rebatch` also protect their source files.
These commands write to a temporary file in the destination directory and
replace the destination only on success. An unrelated output symlink is
replaced in place, leaving its target unchanged.

## Native consumer

```cmake
find_package(ExecuTorchHailo 0.1.0 EXACT CONFIG REQUIRED)
add_executable(app main.cpp)
target_compile_features(app PRIVATE cxx_std_17)
target_compile_options(app PRIVATE -fno-rtti)
target_link_libraries(app PRIVATE ExecuTorchHailo::delegate)
```

`ExecuTorchHailo::delegate` links the shared runtime. The installed package
requires the exact CPU SDK build. For partial delegation add the CPU targets
needed by your PTE. A model with both portable and XNNPACK operators uses
the following additional libraries.

```cmake
target_link_libraries(app PRIVATE
  ExecuTorchHailo::kernels_optimized ExecuTorchHailo::backend_xnnpack)
```

The exported C entry points report ABI (`et_hailo_abi_version`), project
(`et_hailo_version`), SDK (`et_hailo_sdk_version`) and loaded HailoRT
(`et_hailo_hailort_version`) versions in addition to registration.

Include `<executorch_hailo/delegate.h>`, initialize the runtime and verify that
`et_hailo_abi_version() == ET_HAILO_ABI_VERSION`. Check that
`et_hailo_register()` returns zero before loading a Hailo method. The explicit
reference keeps the shared library linked. Configure with
`-DCMAKE_PREFIX_PATH="$SDK;$PREFIX"`. See `examples/minimal/main.cpp` in the full
repository for a complete consumer.

The delegate leaves the installed application's library search path under
CMake control. For a layout with `bin/app` and shared libraries in `lib/`,
use `set_target_properties(app PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")`.
For an application installed in a Python 3.12 virtual environment's `bin/`
with the delegate in `lib/` and the ExecuTorch wheel in `site-packages/`, use

```cmake
set_target_properties(app PROPERTIES INSTALL_RPATH
  "$ORIGIN/../lib;$ORIGIN/../lib/python3.12/site-packages/executorch/lib")
```

For a system-managed library path, leave `INSTALL_RPATH` empty. Check the
installed binary with `readelf -dW "$PREFIX/bin/app"`. Its `RUNPATH` or
`RPATH` should contain no build or SDK installation directories. The
`ExecuTorchHailo::` targets above filter the SDK's explicit search paths.
Linking `executorch::` targets directly can reintroduce those paths even
with `CMAKE_SKIP_RPATH=ON`.

## Partition planning

Strict whole-graph delegation is the default. Plan a trusted export without
an SDK, calibration file or adapter by running `executorch-hailo dry-run
model.pt2 --min-partition-ops 3`, or use the Python API.

```python
from pathlib import Path
import torch
from executorch_hailo.lowering import Build, dry_run, lower

def export_hybrid(model, image):
    graph = torch.export.export(model.eval(), (image,))
    policy = dict(min_partition_ops=3, max_transfer_bytes=4 * 1024 * 1024)
    print(dry_run(graph, **policy))
    build = Build(Path("calibration.npy"), Path("work"), cache_dir=Path("private-cache"))
    program = lower(graph, build, fallback="xnnpack", **policy)
    Path("hybrid.pte").write_bytes(program.buffer)
```

`HailoOperatorSupport` checks the Edge allowlist, dtypes and static shapes.
Each candidate needs one external NCHW activation and one or more NC or
NCHW outputs. The activation must depend on the model input, even when a CPU
operator produces it. Every output must depend on that activation. If a candidate
also returns a value computed only from weights or buffers, partial delegation
leaves the candidate on the CPU. Both `dry_run` and `plan.json` report why.
Tensors crossing the boundary must be contiguous in logical
dimension order. For an NCHW input stored as `torch.channels_last`, call
`x.contiguous()` before export. A packed HEF can also take an explicit
contiguous NHWC input. The report lists operator exclusions, candidate nodes and
rejection reasons. The size estimate counts one float32 input and all
boundary outputs once, excluding weights, padding and SDK overhead. The
minimum excludes tuple projections and `view_copy`. Regions consisting only
of views stay on the CPU in partial delegation. The estimate
does not predict latency or guarantee that DFC accepts a region.

Setting `fallback="portable"` or `"xnnpack"` enables partial delegation
with a default minimum of one. In `lower`, partition limits require an
explicit fallback. XNNPACK gets a second pass and
can leave portable operators. In a [C++ client](#native-consumer), link
`ExecuTorchHailo::kernels_optimized` for CPU operators and add
`ExecuTorchHailo::backend_xnnpack` for XNNPACK. The classification example
links both. An empty selection produces a CPU-only PTE without invoking
the compiler. A compiler error or missing device still fails. There is no
retry on the CPU at runtime.

Use pure deterministic evaluation graphs and one fixed batch-one float32
NCHW input. The actual partition pass records `plan.json` in an empty work
directory. Earlier graph transforms can affect the plan. Each selected
region gets a `hailo_N` subdirectory and one HEF. For intermediate inputs
the exporter replays the unpartitioned Edge graph with real weights one sample
at a time, saving each distinct boundary to a memory-mapped `activation_N.npy`.
Allow disk space for the entire calibration set at every such boundary.
Calibration uses the original floating-point activations. Check accumulated
quantization error separately on held-out data. Keep these files private.
Rebatching applies only to a standalone single-call Hailo PTE.

`lower` captures the final Edge weights for partial delegation automatically.
When composing custom Edge passes, place the partitioner's calibration pass
last so it sees any replaced parameters and buffers. Use a separate
partitioner and output directory for each method.

```python
from executorch.exir import to_edge_transform_and_lower
from executorch_hailo.lowering import HailoPartitioner

def lower_with_passes(graph, build, passes):
    hp = HailoPartitioner(build, min_partition_ops=2)
    return to_edge_transform_and_lower(
        graph, transform_passes=[*passes, hp.calibration_pass], partitioner=[hp]
    )
```

For an existing Edge manager, create the same partitioner `hp` and use
`edge.transform([hp.calibration_pass]).to_backend(hp)`.
If the partitioner cannot match a real weight to the one used by the Edge
graph, intermediate calibration stops before writing activations.

## Optional compiler adapter

An existing HEF is sufficient for the core workflow. To supply your own compiler
for supported image graphs or regions, use the x86-64 environment from
`bash tools/bootstrap.sh aot "$WORK"` or install `uv pip install '.[aot]'` in
a matching SDK environment. The repository provides the ONNX exporter and
adapter protocol. The full repository also provides an optional adapter in
`compilers/dfc` with its own installation guide, dependency lock and tests.
The core package works with any external executable implementing this protocol.

Install the compiler and its adapter in a separate environment on the export
host. Point `HAILO_HEF_COMPILER` at the adapter executable. An explicit
`--compiler` or Python `compiler=` takes precedence. A plain Python interpreter
or SDK command without the adapter protocol cannot handle these requests.

```bash
export HAILO_HEF_COMPILER=/path/to/compiler-venv/bin/adapter
"$WORK/aot/bin/executorch-hailo" check-compiler --timeout-s 60
```

The Python equivalent is `executorch_hailo.compiler.check_compiler()`.
Only protocol 2 is supported. The probe must report its capabilities and
may include dependency versions. For private
troubleshooting, use `check-compiler --verbose` or `check_compiler(verbose=True)`.
This includes additional adapter fields on success or the last 2 KiB of
diagnostics on failure. Review the output before sharing it.
The check runs `<executable> --check` in a temporary directory with no model or
calibration data. The adapter must verify its SDK and required hardware, send
diagnostics to stderr and return one JSON object on stdout on success. It
must return a nonzero exit code on failure. An example successful response follows.

```json
{
  "version": 2, "adapter": "example", "adapter_version": "1.0",
  "compiler_version": "2.0", "target": "hailo8l",
  "capabilities": {
    "input": {"dtype": "float32", "layout": "nchw", "batch": 1},
    "output_layouts": ["nc", "nchw"],
    "min_calibration_samples": 1024,
    "settings": {"optimization_level": 2, "compression_level": 0}
  }
}
```

Lowering runs this check automatically before ONNX export. The check has a
60 second limit, shortened if the build timeout is smaller. The compilation
process has a separate limit of 1800 seconds by default. Both accept positive
finite seconds. A timeout terminates the adapter's process group on Linux.

```python
from pathlib import Path
import torch
from executorch_hailo.compiler import Build
from executorch_hailo.lowering import lower

def export(model, sample, adapter):
    graph = torch.export.export(model.eval(), (sample,))
    build = Build(Path("calibration.npy"), Path("work"), compiler=Path(adapter), timeout_s=1800)
    Path("model.pte").write_bytes(lower(graph, build).buffer)
```

Use an empty output directory. The graph must be pure with one static float32
NCHW input of batch one. For whole-graph `Build`, each output must be a
distinct computed tensor that depends on the image, contiguous float32 NC or
NCHW with fixed batch one. Outputs can be reordered. Returning a constant,
a computation on weights or buffers alone, an input or the same result twice
fails before compilation. For partial delegation these tensor constraints
apply at each delegated region's boundary. See the operator allowlist
in `src/executorch_hailo/operator_support.py`. Strict mode rejects unsupported
operations. The DFC adapter requires at least 1024 finite, preprocessed
float32 NCHW samples as a single NumPy array. The exporter checks rewritten ATen and opset 18 ONNX
outputs independently against the original Edge graph on the first four
samples. Set `Build(validation_samples=...)` alongside the paths to select
1–1024 samples. It requires matching shapes and finite float32 values within
rtol and atol of 1e-4. Per-sample maximum errors go to `validation.json`.
This comparison takes place before quantization. Validate accuracy separately
with representative inputs that were held out from calibration.

The adapter runs as `<executable> <absolute-path-to-request.json>` inside
the output directory. Both processes receive only `HOME`, `LANG`, `LC_ALL`,
`TMPDIR`, `CUDA_VISIBLE_DEVICES` and `OMP_NUM_THREADS` from the caller.
`PATH` starts with the adapter's directory followed by system defaults.
`PYTHONNOUSERSITE=1` disables the user site. The adapter must configure its own
runtime libraries and CUDA paths. Use a trusted executable with these privileges.

All messages use the integer `version=2`. A request carries the advertised
settings and describes the logical ONNX endpoints before device layout
conversion. For example, a classifier receives the following request.

```json
{
  "version": 2, "target": "hailo8l", "onnx": "graph.onnx",
  "input": "image", "outputs": ["out0"], "calibration": "/path/to/calibration.npy",
  "settings": {"optimization_level": 2, "compression_level": 0},
  "tensors": {
    "image": {"dtype": "float32", "layout": "nchw", "shape": [1, 3, 224, 224]},
    "out0": {"dtype": "float32", "layout": "nc", "shape": [1, 1000]}
  }
}
```

Check the logical ONNX endpoints, then write `network.hef` and `streams.json`
before returning success. Echo the complete tensor map. Replace the placeholders
with the lowercase SHA-256 of the HEF bytes and a distinct HEF stream name
for every ONNX output.

```json
{
  "version": 2, "sha256": "<digest>", "outputs": {"out0": "<stream name>"},
  "tensors": {
    "image": {"dtype": "float32", "layout": "nchw", "shape": [1, 3, 224, 224]},
    "out0": {"dtype": "float32", "layout": "nc", "shape": [1, 1000]}
  }
}
```

The exporter checks the tensor map, stream names, HEF size and digest,
then records the names in graph order.
The adapter is responsible for the mapping. During method loading the native
delegate opens the HEF with HailoRT and resolves the names. For multiple outputs,
compare each tensor against a reference to confirm its semantic order.

Keep the output directory private. It contains weights, paths and `compiler.log`.
New directories for compilation use owner-only permissions. When supplying an
existing empty directory, choose permissions appropriate for your data.

### Reuse and diagnostics

`Build(cache_dir=...)` opts into private, local HEF reuse. The key includes
exact ONNX and calibration file hashes, graph endpoints, compiler probe
data, executable hash, protocol and exporter dependencies. A different
page limit can reuse the same HEF. Before ONNX validation and hashing the
exporter removes Torch's `pkg.torch.onnx.stack_trace` node metadata, which
can embed the export environment's path. It retains names and weights.
Cache hits still probe the adapter and
validate the current ONNX graph. Only the HEF, stream map and their checksum
record are cached. A hit produces no new HAR or compiler log. A corrupt
entry fails validation. Use a fresh cache when changing an SDK installation
or external settings without a version change. Use only trusted local
directories. Checksums cannot authenticate a cache supplied by someone else.

The private `manifest.json` records provenance, hashes, cache status, backend
order and the PTE SHA-256 for `lower()`. Partial exports include each build
record. `CompilerError.stage` distinguishes probe, request, initialization,
compilation and timeout failures. Malformed responses and invalid data raise
`ValueError`. A missing executable raises `FileNotFoundError`.

## Troubleshooting

- Python resolves an explicit `register(path)`, then `EXECUTORCH_HAILO_LIBRARY`,
  then the environment's `lib`, then `/usr/local/lib`. When imported from
  the checkout's `src` directory it also checks `build` in that checkout
  before `/usr/local/lib`. For a wheel with a separate native build set
  `EXECUTORCH_HAILO_LIBRARY` to the absolute path of `libexecutorch_hailo.so`.
  After a successful explicit registration a call without path or environment
  override reuses that handle. An explicit choice must exist. Registering a different file in the same
  process fails. Check versions and the actual shared objects loaded by the process.
- If inspection fails, check that `"$HAILORT_PYTHON" -c 'import hailo_platform'`
  works and that the HEF has supported ports. Inspection needs no device.
- If method loading fails, check `hailortcli scan`, device permissions,
  architecture, driver and firmware. Use the SDK revision that produced the PTE.
- The timeout defaults to 10000 ms per request. Pass a positive integer via
  `--timeout-ms` or the Python backend options. After a failed transfer, release
  the method and load a fresh session before retrying. Avoid concurrent calls
  to one method. Batch one and larger batches share one deadline covering
  queue readiness, submission and completion. The delegate rechecks the
  deadline when the millisecond wait returns. It checks both the
  wait result and the callback status before reading any output. The deadline
  determines whether inference can succeed. A call may take longer because
  it must wait for outstanding transfers or shut down the session before
  releasing buffers.
