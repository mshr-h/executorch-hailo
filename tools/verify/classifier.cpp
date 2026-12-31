// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

// Standalone consumer of the installed CMake package. Stream NCHW samples
// and raw logits through pipes so validation uses the same data in all paths.
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch_hailo/delegate.h>

#include <iostream>
#include <stdexcept>
#include <vector>

namespace rt = executorch::runtime;
namespace ext = executorch::extension;

int main(int argc, char** argv) try {
  if (argc != 2) throw std::runtime_error("Expected a classifier PTE");
  rt::runtime_init();
  if (et_hailo_abi_version() != ET_HAILO_ABI_VERSION || et_hailo_register())
    throw std::runtime_error("HailoDelegate registration failed");
  ext::Module module(argv[1], ext::Module::LoadMode::Mmap);
  std::vector<float> data(3 * 224 * 224);
  auto tensor = ext::make_tensor_ptr({1, 3, 224, 224}, data.data());
  size_t count = 0;
  while (std::cin.read(reinterpret_cast<char*>(data.data()),
                       data.size() * sizeof(float))) {
    auto outputs = module.forward(*tensor);
    if (!outputs.ok() || outputs->size() != 1 || !outputs->front().isTensor())
      throw std::runtime_error("Expected one output tensor");
    auto logits = outputs->front().toTensor();
    if (logits.scalar_type() != executorch::aten::ScalarType::Float ||
        logits.dim() != 2 || logits.size(0) != 1 || logits.size(1) != 1000 ||
        logits.strides()[1] != 1)
      throw std::runtime_error("Expected 1000 float32 logits");
    if (!std::cout.write(
            reinterpret_cast<const char*>(logits.const_data_ptr<float>()),
            1000 * sizeof(float)))
      throw std::runtime_error("Logit write failed");
    ++count;
  }
  if (!std::cin.eof() || !count || std::cin.gcount())
    throw std::runtime_error("Expected complete NCHW samples");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
