// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#pragma once

// Register exactly once in the shared runtime used by the caller.
extern "C" int et_whisper_register();
extern "C" const char* et_whisper_sdk_version();

// 0 for CPU, 1 for Hailo, -1 for an unsupported program.
extern "C" int et_whisper_encoder(const char* path);
