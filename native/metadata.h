// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <openssl/sha.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace eth {
constexpr unsigned kMaxBatch = 63;
using Digest = std::array<unsigned char, SHA256_DIGEST_LENGTH>;

inline bool checksum(const void* data, size_t size,
                     const unsigned char* expected) {
  Digest actual;
  return data && size &&
         SHA256(static_cast<const unsigned char*>(data), size, actual.data()) &&
         std::memcmp(expected, actual.data(), actual.size()) == 0;
}

enum class Layout : uint8_t {
  Nchw = 1,
  Nc = 2,
  Fcr = 3,
  Nms = 4,
  Count = 5,
  Nhwc = 6
};

struct Descriptor {
  Layout layout;
  std::string name;
  unsigned classes;
  std::array<unsigned, 4> shape{};
};

// Wire format v2 in _metadata.py. Decode little-endian fields without
// alignment assumptions. Validate all descriptors before opening a device.
struct Metadata {
  unsigned batch = 0, inputs = 0;
  size_t page_size = 0;
  bool quantized = false;
  Digest digest;
  std::string key = "hailo.hef.";
  std::vector<Descriptor> ports;

  bool parse(const void* data, size_t size) {
    if (!ports.empty()) return false;
    constexpr size_t header = 10 + SHA256_DIGEST_LENGTH;
    const auto* p = static_cast<const uint8_t*>(data);
    if (!p || size < header + digest.size() || std::memcmp(p, "ETHL", 4) ||
        p[4] != 2 || p[5] != 1)
      return false;
    const auto* end = p + size - digest.size();
    if (!checksum(p, end - p, end)) return false;
    batch = p[6];
    inputs = p[7];
    const unsigned outputs = p[8];
    if (!inputs || !outputs || !batch || batch > kMaxBatch) return false;
    std::memcpy(digest.data(), p + 9, digest.size());
    constexpr char hex[] = "0123456789abcdef";
    for (auto b : digest) {
      key.push_back(hex[b >> 4]);
      key.push_back(hex[b & 15]);
    }
    const unsigned page_shift = p[header - 1];
    if (page_shift != 12 && page_shift != 14 && page_shift != 16) return false;
    page_size = 1u << page_shift;
    p += header;
    std::set<std::string> names;
    for (unsigned i = 0; i < inputs + outputs; ++i) {
      if (end - p < 6) return false;
      const auto layout = static_cast<Layout>(p[0]);
      const unsigned rank = p[2], length = p[3];
      const unsigned classes = unsigned(p[4]) | unsigned(p[5]) << 8;
      constexpr unsigned ranks[] = {0, 4, 2, 4, 3, 1, 4};
      if (i == 0) quantized = p[1] == 3;
      if (quantized && layout != Layout::Nhwc && layout != Layout::Nc)
        return false;
      if (!p[0] || p[0] >= std::size(ranks) || rank != ranks[p[0]] ||
          p[1] != (quantized                 ? 3
                   : layout == Layout::Count ? 2
                                             : 1) ||
          (layout != Layout::Nms && classes) || length >= 128 ||
          end - p < 6 + 4 * rank + length)
        return false;
      p += 6;
      Descriptor port{layout, {}, classes};
      size_t elements = 1;
      for (unsigned d = 0; d < rank; ++d) {
        const uint32_t value = uint32_t(p[0]) | uint32_t(p[1]) << 8 |
                               uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
        if (!value || value > (1u << 28) / elements) return false;
        elements *= value;
        port.shape[d] = value;
        p += 4;
      }
      if (port.shape[0] != batch) return false;
      for (unsigned j = 0; j < length; ++j)
        if (p[j] == 0 || p[j] > 127) return false;
      port.name.assign(reinterpret_cast<const char*>(p), length);
      if (length && !names.insert(port.name).second) return false;
      p += length;
      const auto first = i ? ports.front().layout : layout;
      if (first == Layout::Fcr) {
        if (!length || layout != Layout::Fcr) return false;
      } else if ((first != Layout::Nchw && first != Layout::Nhwc) ||
                 inputs != 1) {
        return false;
      } else if (layout == Layout::Nms) {
        if (i != 1 || outputs != 2 || !classes || classes > 4096 ||
            port.shape[1] > 4096 || port.shape[2] != 6)
          return false;
        elements = size_t(batch) * classes * (1 + 5 * port.shape[1]);
      } else if (i == 2 && ports[1].layout == Layout::Nms) {
        if (layout != Layout::Count || length) return false;
        // Counts share the NMS stream and do not need a separate binding.
        continue;
      } else if (i && (!length ||
                       (layout != Layout::Nc &&
                        layout != (quantized ? Layout::Nhwc : Layout::Nchw)))) {
        return false;
      }
      const size_t page = page_size, max_bytes = 1u << 30;
      const size_t stride =
          (elements / batch * (quantized ? 1 : sizeof(float)) + page - 1) /
          page * page;
      if (stride > max_bytes / batch) return false;
      ports.push_back(std::move(port));
    }
    return p == end;
  }
};
}  // namespace eth
