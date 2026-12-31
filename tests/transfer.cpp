// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#include "transfer.h"

#include <array>
#include <cassert>
#include <limits>

int main() {
  alignas(4096) uint8_t pages[8192]{};
  assert(eth::direct_frame(pages, 8192, 4096));
  assert(!eth::direct_frame(pages + 1, 4096, 4096));
  assert(!eth::direct_frame(pages, 4095, 4096));
  assert(!eth::direct_frame(nullptr, 4096, 4096));
  assert(eth::frame_stride(4000, 4096) == 4096);
  assert(eth::frame_stride(4096, 4096) == 4096);
  assert(eth::frame_stride(4097, 4096) == 8192);
  assert(eth::frame_stride(4000, 65536) == 65536);
  alignas(4096) uint8_t storage[8192];
  assert(eth::aligned_buffer(storage + 1, 8191, 4000, 4096) == storage + 4096);
  assert(!eth::aligned_buffer(storage + 1, 8190, 4000, 4096));
  assert(!eth::aligned_buffer(storage, 8192, 8193, 4096));
  assert(!eth::aligned_buffer(storage, 8192, 1, 0));
  assert(!eth::aligned_buffer(storage, 8192, 1, 3));
  std::array<float, 6> src = {1, 2, 3, 4, 5, 6}, tmp{}, out{};
  eth::interleave(src.data(), tmp.data(), 2, 3);
  assert((tmp == std::array<float, 6>{1, 3, 5, 2, 4, 6}));
  eth::planar(tmp.data(), out.data(), 2, 3);
  assert(out == src);
  eth::interleave(src.data(), tmp.data(), 3, 2);
  eth::planar(tmp.data(), out.data(), 3, 2);
  assert(out == src);
  float detections[12] = {};
  int64_t count = -1;
  const float boxes[] = {2, .25f, .5f, 1, 1, .5f, 0, 0,  1,
                         1, .4f,  1,   0, 0, 1,   1, .8f};
  assert(eth::unpack(boxes, 17, 2, 2, 640, 320, detections, count));
  assert(count == 2 && detections[4] == .8f && detections[5] == 1 &&
         detections[10] == .5f);
  assert(detections[6] == 320 && detections[7] == 80 && detections[8] == 640 &&
         detections[9] == 320);
  assert(!eth::unpack(boxes, 16, 2, 2, 640, 320, detections, count));
  const float empty[] = {0, 0};
  assert(eth::unpack(empty, 2, 2, 2, 640, 320, detections, count));
  assert(count == 0 && std::all_of(detections, detections + 12,
                                   [](float v) { return v == 0; }));
  for (float invalid :
       {-1.f, 0.5f, 3.f, std::numeric_limits<float>::quiet_NaN()})
    assert(!eth::unpack(&invalid, 1, 1, 2, 640, 320, detections, count));
  return 0;
}
