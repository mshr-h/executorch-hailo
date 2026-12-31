// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace whisper {

constexpr int kEnd = 50257, kContext = 448, kMaxTokens = kContext - 4;
constexpr int kDefaultTokens = 96, kResultSize = kMaxTokens + 3;
enum class Stop { End, Limit, Repetition };

// Number of text tokens to withdraw if the latest suffix is a loop.
int repeated_suffix(const int32_t* ids, int count);

// Non-owning views into immutable ExecuTorch operator arguments.
struct DecoderWeights {
  int width, audio_frames;
  const float *embeddings, *positions;
  const int8_t* matrices;
  size_t matrix_count;
  const float* vectors;
  size_t vector_count;
};

class Decoder {
 public:
  explicit Decoder(DecoderWeights weights);
  ~Decoder();
  void reset(const float* audio);
  // Incrementally consume a prefix and project only its last row.
  void predict(const std::vector<int>& tokens, int position,
               std::vector<float>& scores);

  // The output holds [count, stop reason, decisions, ...text ids].
  void decode(const float* audio, int language, int limit, int32_t* output);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace whisper
