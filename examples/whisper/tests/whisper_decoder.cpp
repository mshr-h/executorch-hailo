// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

// Compare every vocabulary score after cache reuse, rollback and reset with
// full prefix recomputation. No SDK device, model weights or audio required.
#include "whisper_decoder.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
template <class Fn>
void invalid(Fn fn) {
  try {
    fn();
    assert(false);
  } catch (const std::invalid_argument&) {
  }
}

void exercise(int d, int frames, int layers) {
  constexpr int vocab = 51865;
  // Two attention blocks (8 matrices), an MLP (8) and a tied LM head.
  const size_t matrix_count = layers * 16 * d * d + vocab * d;
  // 2 * (norm + Q/K/V/O scales and biases), MLP norm + scales and
  // biases, final norm, vocabulary scales.
  const size_t vector_count = layers * 30 * d + 2 * d + vocab;
  std::vector<int8_t> w(matrix_count);
  std::vector<float> v(vector_count), audio(frames * d), embeddings(10 * d),
      pos(whisper::kContext * d);
  std::minstd_rand rng(42);
  for (auto& x : w) x = int(rng() % 31) - 15;
  for (auto* data : {&audio, &embeddings, &pos})
    for (float& x : *data) x = (int(rng() % 101) - 50) * 0.01f;
  // The scale and offset vectors share storage, as in whisper_decoder.py.
  auto it = v.begin();
  auto fill = [&](int count, float x) { it = std::fill_n(it, count, x); };
  auto norm = [&]() {
    fill(d, 1.f);
    fill(d, 0.f);
  };
  auto linear = [&](int out, bool bias = true) {
    fill(out, 0.002f);
    if (bias) fill(out, 0.f);
  };
  for (int i = 0; i < layers; ++i) {
    for (int j = 0; j < 2; ++j) {
      norm();
      linear(d);
      linear(d, false);
      linear(d);
      linear(d);
    }
    norm();
    linear(4 * d);
    linear(d);
  }
  norm();
  linear(vocab, false);
  assert(it == v.end());
  whisper::DecoderWeights weights{d,          frames,   embeddings.data(),
                                  pos.data(), w.data(), w.size(),
                                  v.data(),   v.size()};
  auto bad = weights;
  --bad.matrix_count;
  invalid([&]() { whisper::Decoder unused(bad); });
  bad = weights;
  --bad.vector_count;
  invalid([&]() { whisper::Decoder unused(bad); });
  whisper::Decoder decoder(weights);
  std::vector<int> tokens = {1, 2, 3, 4, 5, 6, 7};
  tokens.resize(whisper::kContext);
  std::vector<float> scores, ref;
  invalid([&]() { decoder.predict(tokens, 3, scores); });
  decoder.reset(audio.data());
  invalid([&]() { decoder.predict(tokens, whisper::kContext, scores); });
  for (int i = 3; i <= 6; ++i) decoder.predict(tokens, i, scores);
  assert(scores.size() == vocab &&
         std::all_of(scores.begin(), scores.end(),
                     [](float v) { return std::isfinite(v); }));
  decoder.reset(audio.data());
  decoder.predict(tokens, 6, ref);
  assert(ref == scores);
  // Recompute after replacing one token in the prefix.
  tokens[4] = 9;
  for (int i = 4; i <= 6; ++i) decoder.predict(tokens, i, scores);
  assert(ref != scores);
  decoder.reset(audio.data());
  decoder.predict(tokens, 6, ref);
  assert(ref == scores);
  // Same prefix, new window: the previous cross-attention K/V must disappear.
  std::fill(audio.begin(), audio.end(), 0.f);
  decoder.reset(audio.data());
  decoder.predict(tokens, 6, scores);
  assert(scores != ref);
  whisper::Decoder fresh(weights);
  fresh.reset(audio.data());
  fresh.predict(tokens, 6, ref);
  assert(ref == scores);
}
}  // namespace

int main() {
  auto trim = [](std::vector<int32_t> v) {
    return whisper::repeated_suffix(v.data(), v.size());
  };
  assert(trim({1, 1}) == 0);
  assert(trim({1, 1, 1, 1}) == 3);
  assert(trim({1, 2, 1, 2}) == 0);
  assert(trim({1, 2, 1, 2, 1, 2}) == 4);
  assert(trim({1, 2, 3, 1, 2, 3, 1, 2, 3}) == 6);
  assert(trim({7, 1, 2, 3, 4, 1, 2, 3, 4}) == 4);
  assert(trim({1, 2, 3, 4, 5, 1543, 1, 2, 3}) == 3);
  assert(trim({1, 2, 3, 4, 5, 1543, 1, 2, 9}) == 0);
  assert(trim({1, 2, 3, 4, 5, 1231, 1, 2, 3}) == 0);
  exercise(384, 500, 4);
  exercise(512, 250, 6);
}
