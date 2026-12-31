// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <vector>

namespace whisper {

// One instance per set of 80 x 201 Mel weights. The PTE owns the weights.
class LogMel {
 public:
  explicit LogMel(const float* filters);

  // A mono 16 kHz chunk, zero-padded to the requested 5 or 10 second window.
  // Returns a contiguous [frames, 80] array for either encoder.
  std::vector<float> operator()(const double* samples, size_t length,
                                int frames) const;

 private:
  struct Band {
    const float* weights;
    int first, end;
  };
  std::array<Band, 80> bands_;
  std::array<double, 400> window_;
};

}  // namespace whisper
