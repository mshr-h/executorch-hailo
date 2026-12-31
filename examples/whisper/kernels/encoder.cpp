// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#include <executorch/extension/module/module.h>

#include "whisper_kernel.h"

// Python MethodMeta does not yet expose uses_backend(). Inspect only the
// encoder plan, without loading a method or copying the program's weights.
extern "C" int et_whisper_encoder(const char* path) try {
  using executorch::extension::Module;
  Module model(path, Module::LoadMode::Mmap);
  auto meta = model.method_meta("encoder");
  if (!meta.ok()) return -1;
  if (meta->uses_backend("XnnpackBackend")) return 0;
  if (meta->uses_backend("HailoDelegate")) return 1;
  return -1;
} catch (...) {
  return -1;
}
