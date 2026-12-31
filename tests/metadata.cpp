// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#include "metadata.h"

#include <cassert>

int main() {
  // Header with a single NCHW image and NC logits. Include the checksum
  // on malformed inputs to exercise the parser past the integrity check.
  std::vector<uint8_t> bytes{'E', 'T', 'H', 'L', 2, 1, 1, 1, 1};
  bytes.resize(41);
  bytes.push_back(16);
  bytes.insert(bytes.end(),
               {1, 1, 4, 0, 0, 0, 1, 0, 0, 0, 3, 0, 0, 0, 16, 0, 0, 0,  16,
                0, 0, 0, 2, 1, 2, 1, 0, 0, 1, 0, 0, 0, 4, 0,  0, 0, 'x'});
  auto valid = [](std::vector<uint8_t> data, bool corrupt_digest = false) {
    eth::Digest digest;
    SHA256(data.data(), data.size(), digest.data());
    if (corrupt_digest) digest.back() ^= 1;
    data.insert(data.end(), digest.begin(), digest.end());
    return eth::Metadata{}.parse(data.data(), data.size());
  };
  assert(valid(bytes));
  assert(!valid(bytes, true));
  for (size_t i = 0; i < bytes.size(); ++i) {
    auto short_buffer = bytes;
    short_buffer.resize(i);
    assert(!valid(short_buffer));
  }
  for (auto i : {0,  4,  5,  6,  7,  8,  41, 42, 43, 44,
                 45, 46, 48, 64, 65, 66, 67, 68, 70, 78}) {
    auto bad = bytes;
    bad[i] = 255;
    assert(!valid(bad));
  }
  auto old = bytes;
  old[4] = 1;
  old.erase(old.begin() + 41);
  assert(!valid(old));
  auto compact = bytes;
  compact[41] = 12;
  assert(valid(compact));
  compact[42] = 6;
  compact[43] = 3;
  assert(!valid(compact));
  compact[65] = 3;
  assert(valid(compact));
  compact[41] = 13;
  assert(!valid(compact));
  bytes.push_back(0);
  assert(!valid(bytes));
}
