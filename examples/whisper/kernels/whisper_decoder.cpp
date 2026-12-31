// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

// Incremental Whisper text decoder for the ExecuTorch CPU kernel.
#include "whisper_decoder.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#if defined(__aarch64__) && defined(__linux__)
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace whisper {
namespace {
constexpr int kHead = 64, kVocab = 51865;
using Floats = std::vector<float>;

template <typename T>
struct Reader {
  const T* data;
  size_t left;
  const T* take(size_t count) {
    if (count > left) throw std::invalid_argument("Truncated decoder weights");
    auto result = data;
    data += count;
    left -= count;
    return result;
  }
};

struct Parameters {
  Reader<int8_t> matrices;
  Reader<float> vectors;
};

int scalar_dot(const int8_t* a, const int8_t* b, int n) {
  int acc = 0;
  for (int i = 0; i < n; ++i) acc += int(a[i]) * b[i];
  return acc;
}

#if defined(__aarch64__) && defined(__linux__)
// All linear layers have input widths divisible by 64.
__attribute__((target("arch=armv8.2-a+dotprod"))) int arm_dot(const int8_t* a,
                                                              const int8_t* b,
                                                              int n) {
  int32x4_t x = vdupq_n_s32(0), y = x, z = x, w = x;
  for (int i = 0; i < n; i += 64) {
    x = vdotq_s32(x, vld1q_s8(a + i), vld1q_s8(b + i));
    y = vdotq_s32(y, vld1q_s8(a + i + 16), vld1q_s8(b + i + 16));
    z = vdotq_s32(z, vld1q_s8(a + i + 32), vld1q_s8(b + i + 32));
    w = vdotq_s32(w, vld1q_s8(a + i + 48), vld1q_s8(b + i + 48));
  }
  return vaddvq_s32(vaddq_s32(vaddq_s32(x, y), vaddq_s32(z, w)));
}
const auto dot = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) ? arm_dot : scalar_dot;
#else
constexpr auto dot = scalar_dot;
#endif

struct Linear {
  int in, out;
  const int8_t* weight;
  const float *scale, *bias;

  Linear(Parameters& p, int in, int out, bool use_bias = true)
      : in(in),
        out(out),
        weight(p.matrices.take(size_t(in) * out)),
        scale(p.vectors.take(out)),
        bias(use_bias ? p.vectors.take(out) : nullptr) {}

  void row(const float* x, float* y) const {
    alignas(64) int8_t q[4 * 512];
    float peak = 1e-10f;
    for (int i = 0; i < in; ++i) peak = std::max(peak, std::abs(x[i]));
    const float s = peak / 127.f;
    for (int i = 0; i < in; ++i) {
      // Avoid converting a non-finite value to an integer on invalid input.
      q[i] = std::isfinite(x[i]) ? static_cast<int8_t>(std::nearbyint(x[i] / s))
                                 : 0;
    }
#ifdef _OPENMP
    // Parallelize the large vocabulary projection without launching a
    // nested team for each row of the acoustic K/V projections.
    if (out == kVocab) {
#pragma omp parallel for schedule(static)
      for (int i = 0; i < out; ++i)
        y[i] = dot(q, weight + i * in, in) * (s * scale[i]);
      return;
    }
#endif
    for (int i = 0; i < out; ++i) {
      int sum = dot(q, weight + i * in, in);
      y[i] = sum * (s * scale[i]) + (bias ? bias[i] : 0.f);
    }
  }

  void project_audio(const float* src, float* dst, int frames) const {
    if (out > 512 || out % kHead)
      throw std::invalid_argument("Bad audio projection");
    // Cache acoustic keys and values head-major. At decoding time every
    // attention head scans the whole time range for each generated token.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < frames; ++t) {
      alignas(64) float buffer[512];
      row(src + t * in, buffer);
      for (int h = 0; h < out; h += kHead)
        std::copy_n(buffer + h, kHead, dst + h * frames + t * kHead);
    }
  }
};

struct Norm {
  int width;
  const float *gain, *bias;
  Norm(Parameters& p, int d)
      : width(d), gain(p.vectors.take(d)), bias(p.vectors.take(d)) {}

  void apply(const float* src, float* dst) const {
    double mean = 0., variance = 0.;
    for (int i = 0; i < width; ++i) mean += src[i];
    mean /= width;
    for (int i = 0; i < width; ++i) {
      const double x = src[i] - mean;
      variance += x * x;
    }
    const float inv = 1. / std::sqrt(variance / width + 1e-5);
    for (int i = 0; i < width; ++i)
      dst[i] = (src[i] - float(mean)) * inv * gain[i] + bias[i];
  }
};

struct Attention {
  Norm norm;
  Linear query, key, value, output;
  // Each valid row is written before use. Avoid zeroing all 448 self-KV
  // positions every time a short utterance starts.
  std::unique_ptr<float[]> keys, values;

  Attention(Parameters& p, int d, int n)
      : norm(p, d),
        query(p, d, d),
        key(p, d, d, false),
        value(p, d, d),
        output(p, d, d),
        keys(new float[n * d]),
        values(new float[n * d]) {}

  void apply(Floats& state, Floats& scratch, Floats& q, int length,
             bool append) {
    const int d = norm.width;
    norm.apply(state.data(), scratch.data());
    query.row(scratch.data(), q.data());
    if (append) {
      key.row(scratch.data(), keys.get() + (length - 1) * d);
      value.row(scratch.data(), values.get() + (length - 1) * d);
    }
    // For self-attention the valid prefix implements the causal mask. For
    // cross-attention every position in this window is valid.
    float logits[500];
    for (int h = 0; h < d; h += kHead) {
      const int base = append ? h : h * length;
      const int stride = append ? d : kHead;
      float largest = -INFINITY;
      for (int t = 0; t < length; ++t) {
        const float* k = keys.get() + base + t * stride;
        float product = 0;
        for (int i = 0; i < kHead; ++i) product += q[h + i] * k[i];
        logits[t] = product * 0.125f;
        largest = std::max(largest, logits[t]);
      }
      std::fill_n(scratch.data() + h, kHead, 0.f);
      float sum = 0;
      for (int t = 0; t < length; ++t) {
        const float weight = std::exp(logits[t] - largest);
        sum += weight;
        const float* v = values.get() + base + t * stride;
        for (int i = 0; i < kHead; ++i) scratch[h + i] += weight * v[i];
      }
      for (int i = 0; i < kHead; ++i) scratch[h + i] /= sum;
    }
    output.row(scratch.data(), q.data());
    for (int i = 0; i < d; ++i) state[i] += q[i];
  }
};

struct Block {
  Attention self, cross;
  Norm norm;
  Linear up, down;
  Block(Parameters& p, const DecoderWeights& w)
      : self(p, w.width, kContext),
        cross(p, w.width, w.audio_frames),
        norm(p, w.width),
        up(p, w.width, w.width * 4),
        down(p, w.width * 4, w.width) {}
};

}  // namespace

struct Decoder::Impl {
  DecoderWeights w;
  std::vector<Block> blocks;
  Norm final_norm;
  Linear vocab;
  Floats state, scratch, temp;
  int valid = -1;

  static std::vector<Block> layers(Parameters& p, const DecoderWeights& w) {
    std::vector<Block> result;
    const int count = w.width == 384 ? 4 : 6;
    for (int i = 0; i < count; ++i) result.emplace_back(p, w);
    return result;
  }

  Impl(DecoderWeights weights, Parameters p)
      : w(weights),
        blocks(layers(p, w)),
        final_norm(p, w.width),
        vocab(p, w.width, kVocab, false),
        state(w.width),
        scratch(w.width),
        temp(4 * w.width) {
    if (p.matrices.left || p.vectors.left)
      throw std::invalid_argument("Unexpected decoder weights");
  }

  void append(int token) {
    if (token < 0 || token >= kVocab)
      throw std::invalid_argument("Invalid decoder token");
    const int d = w.width;
    for (int i = 0; i < d; ++i)
      state[i] = w.embeddings[token * d + i] + w.positions[valid * d + i];
    for (auto& b : blocks) {
      b.self.apply(state, scratch, temp, valid + 1, true);
      b.cross.apply(state, scratch, temp, w.audio_frames, false);
      b.norm.apply(state.data(), scratch.data());
      b.up.row(scratch.data(), temp.data());
      for (float& x : temp)
        x *= 0.5f * (1.f + std::erf(x * 0.7071067811865475f));
      b.down.row(temp.data(), scratch.data());
      for (int i = 0; i < d; ++i) state[i] += scratch[i];
    }
    ++valid;
  }
};

Decoder::Decoder(DecoderWeights w) {
  if (!((w.width == 384 && w.audio_frames == 500) ||
        (w.width == 512 && w.audio_frames == 250)) ||
      !w.embeddings || !w.positions || !w.matrices || !w.vectors)
    throw std::invalid_argument("Invalid decoder model geometry");
  Parameters p{{w.matrices, w.matrix_count}, {w.vectors, w.vector_count}};
  impl_ = std::make_unique<Impl>(w, p);
}
Decoder::~Decoder() = default;

void Decoder::reset(const float* audio) {
  if (!audio) throw std::invalid_argument("Missing audio features");
  auto& s = *impl_;
  for (auto& b : s.blocks) {
    b.cross.key.project_audio(audio, b.cross.keys.get(), s.w.audio_frames);
    b.cross.value.project_audio(audio, b.cross.values.get(), s.w.audio_frames);
  }
  s.valid = 0;
}

void Decoder::predict(const std::vector<int>& tokens, int position,
                      Floats& scores) {
  auto& s = *impl_;
  if (s.valid < 0 || position < 0 || position >= kContext ||
      tokens.size() != kContext)
    throw std::invalid_argument("Invalid decoder prefix");
  s.valid = std::min(s.valid, position);
  while (s.valid <= position) s.append(tokens[s.valid]);
  s.final_norm.apply(s.state.data(), s.scratch.data());
  scores.resize(kVocab);
  s.vocab.row(s.scratch.data(), scores.data());
}

int repeated_suffix(const int32_t* ids, int count) {
  const auto* end = ids + count;
  // Stop early when a new sentence starts by replaying the beginning of
  // this window. Punctuation IDs refer to the multilingual tokenizer.
  if (count >= 7 && std::equal(ids, ids + 3, end - 3)) {
    switch (end[-4]) {
      case 0:
      case 13:
      case 30:
      case 889:
      case 1543:
      case 1811:
      case 2963:
        return 3;
    }
  }
  // Allow natural doubles such as "very very". Require three copies of
  // 2-3 tokens, or four copies of a single token, before treating it as a loop.
  for (int span = 1; span <= count / 2; ++span) {
    const int copies = span == 1 ? 4 : (span < 4 ? 3 : 2);
    if (count >= span * copies &&
        std::equal(end - span * copies, end - span, end - span * (copies - 1)))
      return span * (copies - 1);
  }
  return 0;
}

void Decoder::decode(const float* audio, int language, int limit,
                     int32_t* output) {
  if (language < 50259 || language >= 50358 || limit < 1 ||
      limit > kMaxTokens || !output)
    throw std::invalid_argument("Invalid Whisper language or token limit");
  reset(audio);
  std::fill_n(output, kResultSize, 0);
  std::vector<int> tokens{50258, language, 50359, 50363};
  tokens.resize(kContext);
  Floats scores;
  auto* ids = output + 3;
  output[1] = int(Stop::Limit);
  for (int n = 0; n < limit; ++n) {
    predict(tokens, n + 3, scores);
    ++output[2];
    // Only text and EOT are legal with the no-timestamps prompt.
    if (!n) scores[220] = -INFINITY;  // Leading blank.
    int best = 0;
    for (int id = 0; id <= kEnd; ++id) {
      if (!std::isfinite(scores[id]) && (n || id != 220))
        throw std::invalid_argument("Non-finite Whisper logits");
      if (scores[id] > scores[best]) best = id;
    }
    if (best == kEnd) {
      output[1] = int(Stop::End);
      break;
    }
    ids[n] = tokens[n + 4] = best;
    output[0] = n + 1;
    if (const int remove = repeated_suffix(ids, n + 1)) {
      output[0] -= remove;
      output[1] = int(Stop::Repetition);
      std::fill_n(ids + output[0], remove, 0);
      break;
    }
  }
}

}  // namespace whisper
