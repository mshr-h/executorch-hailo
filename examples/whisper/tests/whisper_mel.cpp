// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

// Compare the optimized frontend against a direct, full-window DFT. No audio
// files, custom operators, SDK device or external model weights required.
#include "whisper_mel.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
std::vector<double> reference(const std::vector<double>& x, int frames,
                              const float* weights) {
  constexpr double pi = 3.141592653589793;
  std::vector<double> re(201 * 400), im(201 * 400);
  for (int k = 0; k < 201; ++k) {
    for (int j = 0; j < 400; ++j) {
      const double phase = 2 * pi * j / 400;
      const double window = 0.5 - 0.5 * std::cos(phase);
      re[k * 400 + j] = window * std::cos(k * phase);
      im[k * 400 + j] = window * std::sin(k * phase);
    }
  }
  std::vector<double> padded(160 * frames + 400);
  std::copy(x.begin(), x.end(), padded.begin() + 200);
  for (size_t n = 1; n <= 200; ++n) {
    padded[200 - n] = padded[200 + n];
    padded[160 * frames + 199 + n] = padded[160 * frames + 199 - n];
  }
  std::vector<double> result(frames * 80);
  for (int i = 0; i < frames; ++i) {
    double power[201];
    for (int k = 0; k < 201; ++k) {
      double a = 0, b = 0;
      for (int j = 0; j < 400; ++j) {
        a += padded[i * 160 + j] * re[k * 400 + j];
        b += padded[i * 160 + j] * im[k * 400 + j];
      }
      power[k] = a * a + b * b;
    }
    for (int m = 0; m < 80; ++m) {
      double sum = 0;
      for (int k = 0; k < 201; ++k) sum += power[k] * weights[201 * m + k];
      result[i * 80 + m] = std::log10(std::max(sum, 1e-10));
    }
  }
  const double floor = *std::max_element(result.begin(), result.end()) - 8;
  for (auto& v : result) v = (std::max(v, floor) + 4) / 4;
  return result;
}
}  // namespace

int main() {
  std::vector<float> filters(80 * 201);
  // DC, Nyquist, an empty band and bands with non-contiguous support.
  filters[0] = filters[201 + 200] = 1;
  for (int m = 3; m < 80; ++m)
    for (int k = m; k < 201; k += m) filters[201 * m + k] = 0.25f;
  whisper::LogMel mel(filters.data());
  std::minstd_rand random(42);
  for (int frames : {500, 1000}) {
    double zero = 0;
    auto silence = mel(&zero, 1, frames);
    assert(silence.size() == size_t(frames * 80));
    for (float v : silence) assert(v == -1.5f);
    // Include the hop boundary, partial FFT blocks and the right reflection.
    for (int n : {1, 120, 122, 12345, frames * 160 - 1, frames * 160}) {
      std::vector<double> x(n);
      for (auto& v : x) v = (int(random() % 65536) - 32768) / 32768.;
      x.back() = 1;
      auto expected = reference(x, frames, filters.data());
      auto actual = mel(x.data(), x.size(), frames);
      assert(expected.size() == actual.size());
      for (size_t i = 0; i < expected.size(); ++i)
        assert(std::abs(actual[i] - expected[i]) < 1e-6);
    }
    for (size_t n : {size_t(0), size_t(frames * 160 + 1)}) {
      try {
        mel(&zero, n, frames);
        assert(false);
      } catch (const std::invalid_argument&) {
      }
    }
  }
}
