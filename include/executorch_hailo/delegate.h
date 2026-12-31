// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <stdint.h>

#define ET_HAILO_ABI_VERSION 2
#define ET_HAILO_API __attribute__((visibility("default")))

#ifdef __cplusplus
extern "C" {
#endif

// Register before loading a Hailo method. Zero means success.
ET_HAILO_API int et_hailo_register(void);
ET_HAILO_API unsigned et_hailo_abi_version(void);
// All returned strings have static lifetime.
ET_HAILO_API const char* et_hailo_version(void);
ET_HAILO_API const char* et_hailo_sdk_version(void);
ET_HAILO_API const char* et_hailo_hailort_version(void);

// A non-nesting interval on the calling thread. All times are host time.
// Only successfully completed Hailo calls contribute to the counters.
typedef struct et_hailo_profile {
  uint64_t calls, frames;
  uint64_t input_ns, inference_ns, output_ns;
  uint64_t input_bytes, output_bytes;
  uint64_t direct_input_bytes, direct_output_bytes;
} et_hailo_profile;

ET_HAILO_API int et_hailo_profile_begin(void);
ET_HAILO_API int et_hailo_profile_end(et_hailo_profile* result);

#ifdef __cplusplus
}
#endif
