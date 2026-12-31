<!--
SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
SPDX-License-Identifier: MIT
-->

# Whisper Base and Tiny

Run multilingual speech recognition on local PCM16 WAV files with an
ExecuTorch encoder and a CPU decoder with a per-window KV cache. The default
encoder uses a precompiled Hailo-8L HEF. The CPU encoder uses XNNPACK. Both
execute the same `et_hailo::whisper_decode.out` operator from
`libwhisper_kernels.so`. The core delegate does not register this operator.

## Hailo encoder

Start from the full repository root with the [Pi environment](../../README.md)
active. Only the Python example needs the extra packages. The SDK setup has
already installed the matching CPU build of torchao.

```bash
uv pip install -r examples/whisper/requirements.txt
cmake -S . -B "$WORK/build-pi" -DBUILD_WHISPER=ON
cmake --build "$WORK/build-pi" --parallel 2
ctest --test-dir "$WORK/build-pi" --output-on-failure
cmake --install "$WORK/build-pi"
```

Review [asset sources and handling](ASSETS.md) first. Place the listed files
in a local directory or run the explicit `fetch` command. It verifies SHA-256
for existing and downloaded files and refuses to replace mismatched inputs.
The `pack` and transcription commands are offline. Use a separate output
path for the PTE. Packing rejects links to input assets and replaces the
destination only after the complete PTE has been written. For both encoders,
`pack` checks the 80×201 float32 Mel filters and verifies the SHA-256 of
`tokenizer.json` before parsing it. Use the exact file in [ASSETS.md](ASSETS.md)
even when supplying it manually. This pins the 99 language codes to decoder
IDs 50259–50357. If the source of an existing language table is uncertain,
repack the PTE from verified assets.

```bash
export ASSETS="$WORK/whisper-inputs"
python -m examples.whisper fetch tiny "$ASSETS"
python -m examples.whisper pack tiny "$ASSETS" "$WORK/tiny.pte" --hailort-python "$HAILORT_PYTHON"
python -m examples.whisper transcribe "$WORK/tiny.pte" speech.wav --language ja
hailo-whisper "$WORK/tiny.pte" speech.wav ja
```

Replace `tiny` with `base` for Base. The Python runtime checks the encoder
method before registering the delegate. For custom install prefixes set
`WHISPER_KERNEL_LIBRARY` to the kernel library path for Python and
`EXECUTORCH_HAILO_LIBRARY` to the delegate path for either client.

## CPU encoder without HailoRT

A separate environment can build and run the CPU path on a Pi with no Hailo
installation. This role selects `-DBUILD_DELEGATE=OFF -DBUILD_WHISPER=ON` and
installs the example's Python dependencies. The native build skips HailoRT
discovery. Use a new shell and run from the repository root.

```bash
export WORK="$HOME/.cache/et-hailo-cpu"
bash tools/bootstrap.sh cpu "$WORK"
source "$WORK/cpu/bin/activate"
export ASSETS="$WORK/whisper-inputs"
for variant in base tiny; do
  python -m examples.whisper fetch "$variant" "$ASSETS" --encoder cpu
  python -m examples.whisper pack "$variant" "$ASSETS" "$WORK/$variant.pte" --encoder cpu
done
python -m examples.whisper transcribe "$WORK/base.pte" speech.wav --language en
hailo-whisper "$WORK/base.pte" speech.wav en
```

Use separate work directories for CPU and Hailo. Both use the filenames
`base.pte` and `tiny.pte` for the [device checks](../../docs/release.md#device-checks).
The combined build can also run CPU programs. Each PTE contains one encoder,
the CPU text decoder and its constants. The C++ client uses PocketFFT for
the log-Mel frontend and runs without Python. No asset directory is required
after packing.

## Limits

- After a runtime upgrade, check a representative set of recordings for each
  encoder. The CPU path uses dynamic quantization and XNNPACK. Different builds
  can produce different features and transcripts even with the same PTE. To
  reproduce a run, keep the SDK build, PTE, audio, language and token limit fixed.
- Use mono or stereo 16-bit PCM at 16, 24 or 48 kHz. The WAV file size
  limit is 1 GiB.
  Both clients accept standard PCM and WAVE_FORMAT_EXTENSIBLE with the PCM
  subtype and 16 valid bits per sample. They downmix and resample to 16 kHz
  and process non-overlapping windows of 5 seconds for Base
  and 10 seconds for Tiny. Words at boundaries may be split.
- Transcription reads one window at a time. The resampler reads up to 64
  additional input frames on each side to preserve the filter response at
  window boundaries. Transcript and token storage grows with the output.
  The Python helper `read_wav` returns the entire resampled recording in memory.
- Both clients preserve all-zero windows during resampling and skip them
  during inference. These windows contribute no text, tokens or JSON entries.
  An entirely silent file gives empty text and three empty JSON arrays.
  There is no voice activity detector. Background noise and near-silence
  can still produce spurious words.
- Select a Whisper language code explicitly. The default is `ja`. The example
  transcribes without timestamps, automatic language detection or translation.
- `--max-tokens` sets the per-window limit from 1 to 444, default 96. Decoding
  also stops at end of text or a repeated suffix. The C++ `--json` option
  reports token IDs, stop codes (0 end, 1 limit, 2 repetition) and step counts.
  Both clients replace malformed UTF-8 with U+FFFD and drop an incomplete
  final character at the end of each window.
  Treat transcripts and token IDs as private data.
