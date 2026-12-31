// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#include "whisper_kernel.h"

#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/kernel/kernel_runtime_context.h>
#include <executorch/runtime/kernel/operator_registry.h>

#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "whisper_decoder.h"

namespace rt = executorch::runtime;

namespace {
using Type = executorch::aten::ScalarType;
using executorch::aten::Tensor;

void require(bool valid) {
  if (!valid) throw std::invalid_argument("Invalid Whisper decoder arguments");
}

void decode(rt::KernelRuntimeContext& context, rt::Span<rt::EValue*> args) try {
  // Six inputs, the out argument and its aliased return value.
  require(args.size() == 8);
  auto tensor = [&](int i, Type type, int rank) -> Tensor {
    require(args[i] && args[i]->isTensor());
    auto t = args[i]->toTensor();
    require(t.scalar_type() == type && t.dim() == rank && t.const_data_ptr());
    int64_t stride = 1;
    for (int j = rank - 1; j >= 0; --j) {
      require(t.size(j) > 0 && t.strides()[j] == stride &&
              t.size(j) <= INT32_MAX / stride);
      stride *= t.size(j);
    }
    return t;
  };
  const auto audio = tensor(0, Type::Float, 4);
  const auto control = tensor(1, Type::Int, 1);
  const auto embeddings = tensor(2, Type::Float, 2);
  const auto positions = tensor(3, Type::Float, 2);
  const auto matrices = tensor(4, Type::Char, 1);
  const auto vectors = tensor(5, Type::Float, 1);
  auto result = tensor(6, Type::Int, 1);
  const int width = audio.size(3);
  require(audio.size(0) == 1 && audio.size(1) == 1 && control.numel() == 2 &&
          embeddings.size(0) == 51865 && embeddings.size(1) == width &&
          positions.size(0) == whisper::kContext &&
          positions.size(1) == width && result.numel() == whisper::kResultSize);
  const auto* options = control.const_data_ptr<int32_t>();
  const auto* x = audio.const_data_ptr<float>();
  whisper::Decoder decoder(
      {width, int(audio.size(2)), embeddings.const_data_ptr<float>(),
       positions.const_data_ptr<float>(), matrices.const_data_ptr<int8_t>(),
       size_t(matrices.numel()), vectors.const_data_ptr<float>(),
       size_t(vectors.numel())});
  for (int i = 0; i < audio.numel(); ++i) require(std::isfinite(x[i]));
  decoder.decode(x, options[0], options[1], result.mutable_data_ptr<int32_t>());
} catch (const std::bad_alloc&) {
  context.fail(rt::Error::MemoryAllocationFailed);
} catch (const std::exception& e) {
  std::fprintf(stderr, "Whisper decoder failed %s\n", e.what());
  context.fail(rt::Error::InvalidArgument);
}
}  // namespace

extern "C" int et_whisper_register() {
  static const auto result =
      rt::register_kernel(rt::Kernel("et_hailo::whisper_decode.out", decode));
  return static_cast<int>(result);
}

extern "C" const char* et_whisper_sdk_version() { return ETH_SDK_VERSION; }
