// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>

namespace eth {

// Only return memory backed by complete pages inside this scratch allocation.
inline uint8_t* aligned_buffer(void* data, size_t size, size_t bytes,
                               size_t page) {
  if (!data || !page || (page & (page - 1)) || !bytes || bytes > size ||
      page - 1 > SIZE_MAX - bytes)
    return nullptr;
  const size_t rounded = (bytes + page - 1) & ~(page - 1);
  return static_cast<uint8_t*>(std::align(page, rounded, data, size));
}

// Allow a borrowed frame only when the tensor covers whole pages. This also
// protects unrelated arena allocations from writes to the last DMA page.
inline bool direct_frame(const void* data, size_t bytes, size_t page) {
  return data && bytes && page && bytes % page == 0 &&
         reinterpret_cast<uintptr_t>(data) % page == 0;
}

// One independently page-aligned region for each frame of a stream.
inline size_t frame_stride(size_t bytes, size_t page) {
  return (bytes + page - 1) & ~(page - 1);
}

// Keep this loop separate to enable vectorized RGB transfers.
[[gnu::noinline]] inline void interleave(const float* src, float* dst,
                                         size_t pixels, size_t channels) {
  if (channels == 3) {
    for (size_t p = 0; p < pixels; ++p) {
      dst[3 * p] = src[p];
      dst[3 * p + 1] = src[pixels + p];
      dst[3 * p + 2] = src[2 * pixels + p];
    }
    return;
  }
  for (size_t c = 0; c < channels; ++c)
    for (size_t p = 0; p < pixels; ++p)
      dst[p * channels + c] = src[c * pixels + p];
}

inline void planar(const float* src, float* dst, size_t pixels,
                   size_t channels) {
  for (size_t c = 0; c < channels; ++c)
    for (size_t p = 0; p < pixels; ++p)
      dst[c * pixels + p] = src[p * channels + c];
}

// HailoRT packs one count and that many yxyx+score records per class.
// Keep the best limit rows directly in the destination, stable on ties.
inline bool unpack(const float* src, size_t elements, unsigned classes,
                   unsigned limit, unsigned width, unsigned height, float* rows,
                   int64_t& count) {
  if (!classes || !limit) return false;
  count = 0;
  std::fill_n(rows, 6 * limit, 0.0f);
  for (unsigned id = 0; id < classes; ++id) {
    if (!elements) return false;
    --elements;
    const float n = *src++;
    if (!(n >= 0 && n <= limit) || std::trunc(n) != n ||
        static_cast<size_t>(n) > elements / 5)
      return false;
    for (unsigned i = 0; i < static_cast<unsigned>(n);
         ++i, src += 5, elements -= 5) {
      if (!std::all_of(src, src + 5, [](float v) { return std::isfinite(v); }))
        return false;
      unsigned pos = count;
      while (pos > 0 && rows[6 * (pos - 1) + 4] < src[4]) --pos;
      if (pos == limit) continue;
      if (count < limit) ++count;
      float* row = rows + 6 * pos;
      std::memmove(row + 6, row, (count - 1 - pos) * 6 * sizeof(float));
      row[0] = src[1] * width;
      row[1] = src[0] * height;
      row[2] = src[3] * width;
      row[3] = src[2] * height;
      row[4] = src[4];
      row[5] = static_cast<float>(id);
    }
  }
  return true;
}
}  // namespace eth
