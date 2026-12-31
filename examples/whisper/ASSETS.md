<!--
SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
SPDX-License-Identifier: MIT
-->

# External model inputs

No model files or recordings are included. Use the filenames below when
supplying local assets. The optional [fetcher](assets.py) retrieves the selected
checkpoint, tokenizer and Mel filters. Only the Hailo path also retrieves the
corresponding encoder HEF. The tokenizer for Tiny is shared by both variants.
All URLs pin a revision or release. The checksums identify the expected bytes.

| File and source | SHA-256 |
| --- | --- |
| [base.safetensors](https://huggingface.co/openai/whisper-base/resolve/e37978b90ca9030d5170a5c07aadb050351a65bb/model.safetensors) | `07cadb9f25677c8d50df603e66a98fbd842cce45047139baeb16e6219a1e807b` |
| [mel_filters.npz](https://raw.githubusercontent.com/openai/whisper/31243bad24cc746f07d4c8bfdd2d974872cb1803/whisper/assets/mel_filters.npz) | `7450ae70723a5ef9d341e3cee628c7cb0177f36ce42c44b7ed2bf3325f0f6d4c` |
| [tokenizer.json](https://huggingface.co/openai/whisper-tiny/resolve/169d4a4341b33bc18d8881c4b69c2e104e1cc0af/tokenizer.json) | `27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566` |
| [whisper_base_5s_encoder.hef](https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.19.0/hailo8l/whisper_base_5s_encoder.hef) | `85cafc2f9d30f1a1e0d70c3d5cafe34b8fd03401a1ce4484f0bd66f41940cf36` |
| [tiny.safetensors](https://huggingface.co/openai/whisper-tiny/resolve/169d4a4341b33bc18d8881c4b69c2e104e1cc0af/model.safetensors) | `7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395` |
| [whisper_tiny_10s_encoder.hef](https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.19.0/hailo8l/whisper_tiny_10s_encoder.hef) | `a308cabf6e6fdd19352bbb926e21bbcf5241fd3fa7b094d6ef1926fc8cd58b6a` |

## Origins and transformations

- The pinned [Base](https://huggingface.co/openai/whisper-base/blob/e37978b90ca9030d5170a5c07aadb050351a65bb/README.md)
  and [Tiny](https://huggingface.co/openai/whisper-tiny/blob/169d4a4341b33bc18d8881c4b69c2e104e1cc0af/README.md)
  model cards identify Apache-2.0. The decoder repacks weights and quantizes
  projections per row. The CPU encoder combines projection weights, shortens
  positional embeddings and uses dynamic quantization for linear layers. The
  tokenizer is converted to token bytes, offsets and a language table.
- The 80-band Mel filter matrix comes from the pinned [OpenAI Whisper
  repository](https://github.com/openai/whisper/blob/31243bad24cc746f07d4c8bfdd2d974872cb1803/LICENSE)
  with its MIT license. The selected matrix is stored in the PTE.
- The [Hailo-8L model list](https://github.com/hailo-ai/hailo_model_zoo/blob/3f19ede8673c0d050bca24ea02dd6606d52f816c/docs/public_models/HAILO8L/HAILO8L_automatic_speech_recognition.rst)
  links the two encoder HEFs. The corresponding Model Zoo v2.19.0 definitions
  for [Base, 5 seconds](https://github.com/hailo-ai/hailo_model_zoo/blob/3f19ede8673c0d050bca24ea02dd6606d52f816c/hailo_model_zoo/cfg/networks/whisper_base_5s_encoder.yaml#L11-L22)
  and [Tiny, 10 seconds](https://github.com/hailo-ai/hailo_model_zoo/blob/3f19ede8673c0d050bca24ea02dd6606d52f816c/hailo_model_zoo/cfg/networks/whisper_tiny_10s_encoder.yaml#L11-L22)
  both specify `license_name: MIT`. Their license links point to a general
  template. Confirm the notices and terms for the particular compiled file
  with its provider before redistribution. A Hailo PTE embeds the encoder HEF.
- Both CPU and Hailo PTEs contain transformed weights, vocabulary and Mel
  filters. The project's MIT license covers the example code only.
- Supply your own speech file with appropriate consent and usage rights.

Keep inputs, PTEs, transcripts and logs local. A checksum verifies integrity
only. Review each source's terms, including any relevant notices and
[Apache-2.0 redistribution conditions](https://www.apache.org/licenses/LICENSE-2.0),
before sharing any converted program or its contents.
