// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#include "whisper_io.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace whisper {
namespace {
constexpr double kPi = 3.141592653589793;

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void read(std::istream& stream, unsigned char* p, size_t bytes) {
  check(bool(stream.read(reinterpret_cast<char*>(p), bytes)), "Truncated WAV");
}

uint32_t little(const unsigned char* p) {
  return p[0] | (p[1] << 8) | (p[2] << 16) | (uint32_t(p[3]) << 24);
}

bool pcm16(const unsigned char* fmt, uint32_t size) {
  if (size < 16 || (little(fmt + 12) >> 16) != 16) return false;
  const auto format = little(fmt) & 0xffff;
  if (format == 1) return true;
  if (format != 0xfffe || size < 40) return false;  // WAVE_FORMAT_EXTENSIBLE
  const auto extra = little(fmt + 16) & 0xffff;
  const auto valid_bits = little(fmt + 16) >> 16;
  constexpr unsigned char pcm[] = {1,    0, 0, 0,    0, 0,    0x10, 0,
                                   0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71};
  return extra >= 22 && extra <= size - 18 && valid_bits == 16 &&
         std::equal(pcm, pcm + sizeof(pcm), fmt + 24);
}

}  // namespace

WavReader::WavReader(std::istream& stream) : stream_(stream) {
  stream.seekg(0, std::ios::end);
  const auto length = stream.tellg();
  check(length >= 44 && length <= (1u << 30), "Invalid WAV file or size");
  stream.seekg(0);
  unsigned char header[40];
  read(stream, header, 12);
  check(little(header) == 0x46464952 && little(header + 8) == 0x45564157,
        "Expected RIFF WAV");
  const size_t end = 8ull + little(header + 4);
  check(end >= 44 && end <= size_t(length), "Invalid WAV size");
  for (size_t offset = 12; offset + 8 <= end;) {
    stream.seekg(offset);
    read(stream, header, 8);
    const auto tag = little(header), size = little(header + 4);
    offset += 8;
    check(size <= end - offset, "Truncated WAV");
    if (tag == 0x20746d66) {  // fmt
      read(stream, header, std::min<size_t>(size, sizeof(header)));
      check(pcm16(header, size), "Expected PCM16");
      channels_ = little(header) >> 16;
      rate_ = little(header + 4);
      check((channels_ == 1 || channels_ == 2) &&
                (rate_ == 16000 || rate_ == 24000 || rate_ == 48000),
            "Expected mono/stereo 16, 24 or 48 kHz");
      check((little(header + 12) & 0xffff) == 2 * channels_ &&
                little(header + 8) == rate_ * 2 * channels_,
            "Invalid PCM frame size or byte rate");
    } else if (tag == 0x61746164) {  // data
      check(channels_ && size && size % (2 * channels_) == 0,
            "Invalid WAV data");
      data_ = stream.tellg();
      frames_ = size / (2 * channels_);
      break;
    }
    offset += size + (size & 1u);
  }
  check(frames_, "Missing WAV samples");
  if (rate_ == 16000) return;
  // Match the Python 129-tap low-pass filter.
  const double hz = 0.645 * 24000 / rate_;
  double total = 0;
  for (int i = -64; i <= 64; ++i) {
    const auto s = i == 0 ? 1. : std::sin(kPi * i * hz) / (kPi * i * hz);
    kernel_.push_back(s *
                      std::cyl_bessel_i(0, 8 * std::sqrt(1. - i * i / 4096.)));
    total += kernel_.back();
  }
  for (auto& weight : kernel_) weight /= total;
}

std::vector<double> WavReader::next(size_t window) {
  if (position_ == frames_) return {};
  check(window && window <= SIZE_MAX / rate_ && window * rate_ % 16000 == 0,
        "Expected a window spanning whole input samples");
  const auto size = std::min(window * rate_ / 16000, frames_ - position_);
  const auto margin = kernel_.size() / 2;
  const auto left = std::min(position_, margin);
  const auto right = std::min(frames_ - position_ - size, margin);
  stream_.seekg(data_ + std::streamoff((position_ - left) * channels_ * 2));
  std::vector<unsigned char> bytes((left + size + right) * channels_ * 2);
  read(stream_, bytes.data(), bytes.size());
  position_ += size;

  // Pad only at file boundaries. Neighbouring windows supply filter context.
  std::vector<double> mono(size + 2 * margin);
  for (size_t i = margin - left, n = 0; n < bytes.size(); ++i) {
    int sum = 0;
    for (size_t c = 0; c < channels_; ++c, n += 2)
      sum += static_cast<int16_t>(bytes[n] | (bytes[n + 1] << 8));
    mono[i] = double(sum) / (channels_ * 32768.);
  }
  if (!margin) return mono;
  std::vector<double> out((size * 16000 + rate_ - 1) / rate_);
  const auto first = mono.begin() + margin;
  if (std::all_of(first, first + size, [](double v) { return v == 0; }))
    return out;

  auto filtered = [&](size_t i) {
    double y = 0;
    for (size_t j = 0; j < kernel_.size(); ++j) y += mono[i + j] * kernel_[j];
    return y;
  };
  for (size_t i = 0; i < out.size(); ++i) {
    const double t = i * rate_ / 16000.;
    const size_t a = t;
    out[i] = filtered(a);
    if (t != a && a + 1 < size) out[i] += (t - a) * (filtered(a + 1) - out[i]);
  }
  return out;
}

}  // namespace whisper
