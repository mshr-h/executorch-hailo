// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch_hailo/delegate.h>

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace rt = executorch::runtime;
namespace ext = executorch::extension;

int main(int argc, char** argv) try {
  if (argc != 3) {
    std::cerr << "Usage: hailo-minimal MODEL.pte INPUT.f32\n";
    return argc == 2 && std::string(argv[1]) == "--help" ? 0 : 2;
  }
  rt::runtime_init();
  if (et_hailo_abi_version() != ET_HAILO_ABI_VERSION)
    throw std::runtime_error("Hailo delegate ABI mismatch");
  if (et_hailo_register() != 0) throw std::runtime_error("Registration failed");
  ext::Module model(argv[1], ext::Module::LoadMode::Mmap);
  auto meta = model.method_meta("forward");
  if (!meta.ok() || meta->num_inputs() != 1)
    throw std::runtime_error("Expected forward with one input");
  auto info = meta->input_tensor_meta(0);
  if (!info.ok() ||
      info->scalar_type() != executorch::aten::ScalarType::Float ||
      !info->nbytes() || info->nbytes() > (1u << 30))
    throw std::runtime_error("Invalid float32 input metadata");
  std::vector<float> input(info->nbytes() / sizeof(float));
  std::ifstream file(argv[2], std::ios::binary);
  if (!file.read(reinterpret_cast<char*>(input.data()), info->nbytes()) ||
      file.peek() != EOF)
    throw std::runtime_error("Expected a complete contiguous float32 tensor");
  auto sizes = info->sizes();
  auto tensor =
      ext::make_tensor_ptr({sizes.begin(), sizes.end()}, input.data());
  auto outputs = model.forward(*tensor);
  if (!outputs.ok()) throw std::runtime_error("Inference failed");
  for (const auto& output : *outputs) {
    if (!output.isTensor()) throw std::runtime_error("Expected tensor outputs");
    std::cout << "Output shape";
    for (auto size : output.toTensor().sizes()) std::cout << ' ' << size;
    std::cout << '\n';
  }
  return 0;
} catch (const std::exception& ex) {
  std::cerr << ex.what() << '\n';
  return 1;
}
