// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <string>
#include <string_view>

namespace examples {
// A single Whisper window can end in a partial UTF-8 sequence.
// For strict input such as labels, the decoded string must match the input.
inline std::string decode_utf8(std::string_view bytes) {
  // Match Python's incremental UTF-8 decoder with errors="replace".
  std::string text;
  for (size_t i = 0; i < bytes.size();) {
    const unsigned char lead = bytes[i];
    if (lead < 0x80) {
      text += bytes[i++];
      continue;
    }
    if (lead < 0xc2 || lead > 0xf4) {
      text += "\xef\xbf\xbd";
      ++i;
      continue;
    }
    const size_t length = lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
    size_t valid = 1;
    for (; valid < length; ++valid) {
      if (i + valid == bytes.size()) return text;
      const unsigned char next = bytes[i + valid];
      if ((next & 0xc0) != 0x80) break;
      if (valid == 1) {
        // Exclude overlong forms, surrogate code points and values above
        // U+10FFFF.
        if ((lead == 0xe0 && next < 0xa0) || (lead == 0xf0 && next < 0x90) ||
            (lead == 0xf4 && next > 0x8f))
          break;
        if (lead == 0xed && next >= 0xa0) {
          if (i + 2 == bytes.size()) return text;
          break;
        }
      }
    }
    if (valid == length)
      text.append(bytes.substr(i, length));
    else
      text += "\xef\xbf\xbd";
    i += valid;
  }
  return text;
}
}  // namespace examples
