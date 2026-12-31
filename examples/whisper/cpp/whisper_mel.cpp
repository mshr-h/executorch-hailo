// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#include "whisper_mel.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

// Keep a single 400-point plan. The runner controls CPU parallelism.
#define POCKETFFT_CACHE_SIZE 1
#define POCKETFFT_NO_MULTITHREADING
#include "pocketfft_hdronly.h"

namespace whisper {
namespace {
constexpr size_t kFFT = 400, kHalf = kFFT / 2, kBins = kHalf + 1;
constexpr size_t kHop = 160, kBlock = 8;
constexpr double kPi = 3.141592653589793;
using Complex = std::complex<double>;
}  // namespace

LogMel::LogMel(const float* filters) {
  for (size_t n = 0; n < kFFT; ++n)
    window_[n] = 0.5 - 0.5 * std::cos(2 * kPi * n / kFFT);
  // Mel triangles have narrow support. Keep the original summation order,
  // including any internal zeros and empty bands in a custom filter bank.
  for (auto& band : bands_) {
    band = {filters, 0, kBins};
    while (band.first < band.end && !filters[band.first]) ++band.first;
    while (band.end > band.first && !filters[band.end - 1]) --band.end;
    filters += kBins;
  }
}

std::vector<float> LogMel::operator()(const double* samples, size_t length,
                                      int frames) const {
  if ((frames != 500 && frames != 1000) || !samples || !length ||
      length > frames * kHop)
    throw std::invalid_argument("Invalid Whisper audio window");

  // The STFT is centered after zero padding to the model's fixed length.
  // A frame starting at i*hop - 200 can overlap audio even past its end.
  const size_t active =
      std::min<size_t>(frames, (length + kHalf + kHop - 1) / kHop);
  std::vector<double> padded(active * kHop + kFFT);
  std::copy_n(samples, length, padded.begin() + kHalf);
  for (size_t n = 1; n <= kHalf; ++n) padded[kHalf - n] = padded[kHalf + n];
  if (active == static_cast<size_t>(frames)) {
    const size_t last = kHalf + frames * kHop - 1;
    for (size_t n = 1; n <= kHalf; ++n) padded[last + n] = padded[last - n];
  }

  // Batch several frames per real FFT call while keeping scratch space
  // independent of the number of frames in the model.
  double input[kBlock * kFFT], power[kBins];
  Complex spectrum[kBlock * kBins];
  std::vector<double> logs(active * bands_.size());
  const pocketfft::stride_t in_stride{sizeof(double) * kFFT, sizeof(double)};
  const pocketfft::stride_t out_stride{sizeof(Complex) * kBins,
                                       sizeof(Complex)};
  for (size_t block = 0; block < active; block += kBlock) {
    const size_t count = std::min(kBlock, active - block);
    for (size_t j = 0; j < count; ++j) {
      const double* frame = padded.data() + (block + j) * kHop;
      for (size_t n = 0; n < kFFT; ++n)
        input[j * kFFT + n] = frame[n] * window_[n];
    }
    pocketfft::r2c({count, kFFT}, in_stride, out_stride, 1, pocketfft::FORWARD,
                   input, spectrum, 1.0);
    for (size_t j = 0; j < count; ++j) {
      for (size_t k = 0; k < kBins; ++k)
        power[k] = std::norm(spectrum[j * kBins + k]);
      auto* dst = logs.data() + (block + j) * bands_.size();
      for (const auto& band : bands_) {
        double v = 0;
        for (int k = band.first; k < band.end; ++k)
          v += band.weights[k] * power[k];
        *dst++ = std::log10(std::max(v, 1e-10));
      }
    }
  }

  const double floor = *std::max_element(logs.begin(), logs.end()) - 8;
  auto normalize = [floor](double v) { return (std::max(v, floor) + 4) / 4; };
  // A silent frame starts at log10(1e-10), then uses the same global floor.
  std::vector<float> result(frames * bands_.size(), normalize(-10));
  std::transform(logs.begin(), logs.end(), result.begin(), normalize);
  return result;
}

}  // namespace whisper
