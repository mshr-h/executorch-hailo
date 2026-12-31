<!--
SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
SPDX-License-Identifier: MIT
-->

# Local release review

## Device checks

Follow the example instructions to build the selected programs and clients.
Use the active Pi environment and absolute paths to your own files. These
checks run locally on reviewed code. Leave variables unset to skip a group.
Run only the sections for components you built. Install each example's test
dependencies before collecting its tests, even with the device variables unset.

| Group | Environment variables |
| --- | --- |
| Native registration | `EXECUTORCH_HAILO_LIBRARY` and, for Whisper, `WHISPER_KERNEL_LIBRARY` |
| Classification CPU fallback | `HAILO_TEST_CLASSIFY_RUNNER` for both portable operators and XNNPACK, no device needed |
| Core hardware | `HAILO_TEST_CLASSIFIER` for a single 224×224 RGB input and 1000 logits, batch one |
| Direct output buffers | `HAILORT_PYTHON` and `HAILO_TEST_DIRECT_HEF` for a UINT8 image HEF whose individual output frames each occupy a whole number of host pages |
| Classification | `HAILO_TEST_RESNET18`, `HAILO_TEST_MOBILENET_V2`, `HAILO_TEST_CLASSIFY_RUNNER` for batch-one classifiers with Hailo execution and 1000 logits |
| Whisper | `HAILO_TEST_WHISPER` and/or `HAILO_TEST_WHISPER_CPU` directories containing `tiny.pte` and `base.pte`, plus `HAILO_TEST_WHISPER_RUNNER` and `HAILO_TEST_WAV` |

When both classifiers are set, the tests compare the embedded HEF hashes
for `forward`. This catches duplicate networks even after repacking. Verify
each model against its export manifest to establish its identity.
The direct I/O tests use three distinct inputs and compare each result
with a forced copy as buffers switch between page-aligned and other valid
addresses. The runtime also rejects a contiguous float32 input at byte offset
one, even when direct transfers are disabled.
The direct classifier input test skips hosts where a 602,112-byte frame does
not span whole pages, including hosts with 16 or 64 KiB pages.
Keep [CPU and Hailo Whisper programs](../examples/whisper/README.md) in
separate directories. Both are checked for the expected encoder backend
and window length (80,000 samples for Base, 160,000 for Tiny).

Use a short Japanese PCM16 speech clip within a single Base window for the
Whisper tests. All-zero clips are rejected. The clip should decode to
multiple tokens, ending before the default limit. With a one-token limit
the tests require the same first token and a limit stop after one decision.
Use `-m native` to run
the CPU Whisper checks without a Hailo device. A classifier that takes
longer than the 1 ms test timeout is needed
to exercise recovery. Keep test output local.

```bash
export EXECUTORCH_HAILO_LIBRARY="$VIRTUAL_ENV/lib/libexecutorch_hailo.so"
python -m pytest tests -rs

# Image classification
uv pip install -r examples/classification/requirements.txt
export HAILO_TEST_CLASSIFY_RUNNER="$VIRTUAL_ENV/bin/hailo-classify"
python -m pytest examples/classification -rs

# Whisper
uv pip install -r examples/whisper/requirements.txt
export WHISPER_KERNEL_LIBRARY="$VIRTUAL_ENV/lib/libwhisper_kernels.so"
export HAILO_TEST_WHISPER_RUNNER="$VIRTUAL_ENV/bin/hailo-whisper"
python -m pytest examples/whisper -rs
```

Also exercise a CPU-only build with no delegate installed. Verify that a
separate CMake consumer can register the installed delegate, load a PTE with
no external HEF and run with no interpreter on PATH.

For the [optional DFC adapter](../compilers/dfc/README.md), test the source
distribution in a clean environment with a local SDK wheel. Run the GPU smoke
test in both default and `--hybrid` modes and [export both classifiers](../examples/classification/README.md#export).
On the Pi, check that the PTE contains the exact HEF and compare its unmodified
float32 logits against the same HEF run directly through HailoRT. Use the same
preprocessed input for both paths, transposing NCHW to NHWC for HailoRT.
Check every output for finiteness and equality with rtol and atol of 1e-5.
Repeat the export with an empty output directory and the same private cache.
Check the manifest, PTE hash and cache hit. Test aligned and unaligned inputs
and outputs against forced copying. For direct output checks, prefer a
multi-output HEF and verify that rebinding to a byte offset disables direct
transfer and restoring alignment enables it. Compare raw uint8 against
HailoRT in UINT8 mode.
For a hybrid graph, replay the individual HEFs and CPU operators in graph
order and check both delegate counts and outputs.
Test the matching core, runtime and adapter together. Verify that outdated
metadata, compiler messages and native ABI versions are rejected. For SDK
upgrades, repackage the same HEFs and compare outputs on the same device
and input tensors. Report changes from recompilation separately. For speech,
compare token sequences, Japanese character error rate and English word error
rate with fixed thread counts,
language and token settings. Exclude initialization and warmup from latency
and real-time factor measurements. Keep device results, inputs and artifacts
outside the repository.

## Classifier output check

Use the installed SDK, core and native delegate from the same version. Supply
a batch-one classifier, its exact HEF, a separate HailoRT interpreter and
a held-out array of preprocessed float32 `[N,3,224,224]` images. Use the
[same preprocessing](../examples/classification/README.md#export) as for
calibration, with the preset for the model being verified. Start from
the full source root in the active Pi environment.

```bash
export SDK="$VIRTUAL_ENV/lib/python3.12/site-packages/executorch"
cmake -S tools/verify -B "$WORK/verify" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$VIRTUAL_ENV;$SDK"
cmake --build "$WORK/verify"
cmake --install "$WORK/verify" --prefix "$WORK/installed"
readelf -dW "$WORK/installed/bin/verify-classifier"
python tools/verify/compare.py --runner "$WORK/verify/verify-classifier" \
  --pte model.pte --hef network.hef --images evaluation.npy \
  --hailort-python "$HAILORT_PYTHON"
```

Check the [installed search path](backend.md#native-consumer) separately
from the build tree. The default verifier install should have no `RPATH`
or `RUNPATH`, including when configured with `-DCMAKE_SKIP_RPATH=ON`.
Repeat with `-DVERIFY_HYBRID=ON` in a separate build directory. Confirm
that both the XNNPACK backend and optimized kernels appear in `NEEDED`
and the SDK path is still absent.

The verifier checks the HEF digest before inference. It runs direct HailoRT
and the external C++ consumer in separate processes, followed by Python
ExecuTorch. The C++ consumer runs with an empty executable search path.
The script checks all 1000 logits per sample for finite values and numerical
agreement and reports the maximum absolute error and Top-1 agreement.
Temporary storage must accommodate the raw inputs and outputs.

## Build and inspect a candidate

Run from a clean Git checkout of the candidate commit with Python 3.12 and
uv 0.14.0, the same version as CI. Choose an empty destination outside the
repository. These commands run locally and leave the Git index unchanged.

```bash
export WORK="$(mktemp -d)"
python tools/check_dependencies.py
bash tools/update_locks.sh --check
python -m unittest discover -s tools
uvx reuse==6.3.0 lint
python tools/package_release.py "$WORK/candidate"
(cd "$WORK/candidate" && sha256sum -c SHA256SUMS)
python tools/package_release.py "$WORK/repeat"
cmp "$WORK/candidate/SHA256SUMS" "$WORK/repeat/SHA256SUMS"
```

The builder snapshots the reviewed files once and produces `source.zip`, a
source distribution and a wheel for each package, and `SHA256SUMS`. It checks
the file lists, local Markdown links, license metadata, `Requires-Python`,
declared extras, dependencies, normalized sdist headers, wheel tags,
`Root-Is-Purelib` and RECORD entries. The core sdist uses `docs/package.md`
as its standalone package description. The full checkout uses `README.md`.

For a local preview that includes uncommitted files, use
`python tools/package_release.py --preview "$WORK/preview"`. Preview mode
still checks the allowlist. Keep previews separate and build again from the
chosen commit before distributing. To compare existing files with the source
tree, pass the archive paths to `python tools/check_release.py`.

## Native runtime wheel

On a Linux aarch64 Pi with the matching SDK, CMake, binutils, OpenSSL 3 and
HailoRT development packages, add the native wheel to the same snapshot.
Use a separate destination for this six-artifact build.

```bash
export SDK="$VIRTUAL_ENV/lib/python3.12/site-packages/executorch"
python tools/package_release.py --runtime-sdk "$SDK" "$WORK/pi-candidate"
(cd "$WORK/pi-candidate" && sha256sum -c SHA256SUMS)
bash tools/bootstrap.sh pi "$WORK/clean" "$WORK/pi-candidate"
```

The builder runs CTest and checks the AArch64 ELF, dynamic dependencies,
exported C symbols, relative loader paths, notices, wheel tags and RECORD.
This is a platform-specific `py3-none-linux_aarch64` wheel for the tested
system ABI. Check the target's glibc and C++ runtime compatibility. It makes
no manylinux claim. Repeat the build on the same host and compare hashes.
Use the new environment for the classifier output check. Public CI tests the
portable code and a clean core wheel install without private SDKs or devices.

## Review before sharing

- Review authorship, contributor rights and any imported code. Confirm notices,
  upstream hashes, dependency changes, model provenance and the scope of
  redistribution with the relevant rights holders. Confirm applicable agreements
  before disclosing technical, performance or comparative information.
- Review the adapter's SDK calls, installation instructions, upstream
  documentation and separately agreed terms before publication. The MIT
  notice on the adapter grants no rights to the SDK. Verify both packages
  separately, including the adapter's lock file and dependency metadata.
  Cross-check the [public API references](../compilers/dfc/README.md#public-api-references)
  against the pinned SDK version and the adapter tests. Keep the reference
  table and the tested runner interface in sync when changing a call or setting.
- Identify the terms accepted when obtaining the SDK and hardware. Where
  applicable, review [Hailo's EULA](https://hailo.ai/terms-and-conditions/terms-of-use/end-user-license-agreement/)
  sections 1, 2 and 4 and the [terms of sale](https://hailo.ai/terms-and-conditions/terms-and-conditions-of-sale/)
  section 5(b). Record the basis for third-party integration and technical
  disclosures separately from the source references. Resolve any required
  permissions before sharing code or results. Check any terms specific to
  evaluation or pre-release products.
- Review the project name and affiliation statement. Enable a private reporting
  channel and check CI permissions. Never run external pull requests on private
  hardware or with credentials. Do not publish build directories or job logs.
- Inspect the full Git history, messages, links and file contents. Confirm that
  author and committer names and email addresses are intended for public use.
  Check for credentials with a dedicated secret scanner.
  The automated allowlist and text patterns cover common mistakes only.
- Review the Git archive, source distribution, Python wheel and native installation
  separately. Confirm that the Python package excludes examples, native binaries
  and assets. Check installed notices and loader paths. Test a clean unpacked
  source distribution as well as the full repository.
- Keep decisions, permission records and private validation data outside Git.
  Publishing requires a separate decision by the maintainer.
