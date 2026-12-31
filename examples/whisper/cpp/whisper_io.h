// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <istream>
#include <vector>

namespace whisper {

class WavReader {
 public:
  explicit WavReader(std::istream& stream);
  // Read one mono 16 kHz window. Empty only at end of file.
  std::vector<double> next(size_t window);

 private:
  std::istream& stream_;
  std::streampos data_;
  size_t channels_ = 0, rate_ = 0, frames_ = 0, position_ = 0;
  std::vector<double> kernel_;
};

}  // namespace whisper
