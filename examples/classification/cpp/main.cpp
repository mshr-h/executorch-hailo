// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch_hailo/delegate.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../utf8.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_MAX_DIMENSIONS 16384
#include "stb_image.h"

namespace {
namespace rt = executorch::runtime;
namespace ext = executorch::extension;
using Type = executorch::aten::ScalarType;
constexpr int side = 224;
constexpr int pixels = side * side;

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

struct Args {
  std::string model, preset, labels;
  std::vector<std::string> images;
};

Args parse(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    std::string option = argv[i];
    require(++i < argc, "Missing value for " + option);
    if (option == "--model")
      args.model = argv[i];
    else if (option == "--preprocess")
      args.preset = argv[i];
    else if (option == "--image")
      args.images.emplace_back(argv[i]);
    else if (option == "--labels")
      args.labels = argv[i];
    else
      throw std::runtime_error("Unknown option " + option);
  }
  require(!args.model.empty() && !args.images.empty(),
          "Provide --model and --image");
  require(args.preset == "resnet18" || args.preset == "mobilenet_v2" ||
              args.preset == "rgb255",
          "Specify --preprocess resnet18, mobilenet_v2 or rgb255");
  return args;
}

void preprocess(const std::string& path, const std::string& preset,
                float* out) {
  int w, h, components;
  std::unique_ptr<unsigned char, decltype(&stbi_image_free)> data(
      stbi_load(path.c_str(), &w, &h, &components, 3), &stbi_image_free);
  require(bool(data), "Cannot decode " + path);
  const int edge = preset == "mobilenet_v2" ? 232 : 256;
  const int rw = edge * w / std::min(w, h), rh = edge * h / std::min(w, h);
  // Sample only the center crop at pixel centers, in RGB order.
  const int left = (rw - side) / 2, top = (rh - side) / 2;
  constexpr float mean[] = {0.485f, 0.456f, 0.406f},
                  sd[] = {0.229f, 0.224f, 0.225f};
  for (int y = 0; y < side; ++y) {
    const double v =
        std::clamp((y + top + 0.5) * h / rh - 0.5, 0., double(h - 1));
    int y0 = int(v), y1 = std::min(y0 + 1, h - 1);
    double dy = v - y0;
    for (int x = 0; x < side; ++x) {
      const double u =
          std::clamp((x + left + 0.5) * w / rw - 0.5, 0., double(w - 1));
      int x0 = int(u), x1 = std::min(x0 + 1, w - 1);
      double dx = u - x0;
      for (int c = 0; c < 3; ++c) {
        auto at = [&](int col, int row) {
          return data.get()[3 * (row * w + col) + c];
        };
        float value = (1 - dy) * ((1 - dx) * at(x0, y0) + dx * at(x1, y0)) +
                      dy * ((1 - dx) * at(x0, y1) + dx * at(x1, y1));
        if (preset != "rgb255")
          value = (std::round(value) / 255.f - mean[c]) / sd[c];
        out[c * pixels + y * side + x] = value;
      }
    }
  }
}

void show(const float* scores, int count,
          const std::vector<std::string>& labels) {
  require(std::all_of(scores, scores + count,
                      [](float a) { return std::isfinite(a); }),
          "Non-finite logits");
  std::vector<int> ids(count);
  std::iota(ids.begin(), ids.end(), 0);
  const auto end = ids.begin() + std::min(count, 5);
  std::partial_sort(ids.begin(), end, ids.end(), [&](int i, int j) {
    return scores[i] == scores[j] ? i < j : scores[i] > scores[j];
  });
  auto weight = [&](int i) {
    return std::exp(double(scores[i]) - scores[ids.front()]);
  };
  double total = 0;
  for (int id : ids) total += weight(id);
  for (auto i = ids.begin(); i != end; ++i) {
    std::cout << *i << " " << weight(*i) / total;
    if (!labels.empty()) std::cout << " " << labels[*i];
    std::cout << '\n';
  }
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc == 2 && std::string(argv[1]) == "--help") {
    std::cout
        << "hailo-classify --model MODEL.pte --image PHOTO [--image PHOTO ...] "
           "--preprocess resnet18|mobilenet_v2|rgb255 [--labels FILE]\n";
    return 0;
  }
  auto args = parse(argc, argv);
  rt::runtime_init();
  require(et_hailo_abi_version() == ET_HAILO_ABI_VERSION,
          "Hailo delegate ABI mismatch");
  require(et_hailo_register() == 0, "Registration failed");
  ext::Module model(args.model, ext::Module::LoadMode::Mmap);
  auto meta = model.method_meta("forward");
  require(meta.ok() && meta->num_inputs() == 1 && meta->num_outputs() == 1,
          "Expected a classifier");
  auto info = meta->input_tensor_meta(0);
  require(info.ok() && info->scalar_type() == Type::Float &&
              info->sizes().size() == 4,
          "Expected NCHW input");
  auto shape = info->sizes();
  require(shape[0] >= 1 && shape[0] <= 63 &&
              size_t(shape[0]) == args.images.size() && shape[1] == 3 &&
              shape[2] == side && shape[3] == side,
          "Expected one RGB image per 224x224 batch entry");
  std::vector<float> input(args.images.size() * 3 * pixels);
  for (size_t i = 0; i < args.images.size(); ++i)
    preprocess(args.images[i], args.preset, input.data() + i * 3 * pixels);
  auto tensor =
      ext::make_tensor_ptr({shape.begin(), shape.end()}, input.data());
  auto outputs = model.forward(*tensor);
  require(outputs.ok() && outputs->size() == 1 && outputs->front().isTensor(),
          "Inference failed");
  auto logits = outputs->front().toTensor();
  require(logits.scalar_type() == Type::Float && logits.dim() == 2 &&
              logits.size(0) == shape[0] && logits.size(1) > 0,
          "Expected [batch, classes] logits");
  std::vector<std::string> labels;
  if (!args.labels.empty()) {
    std::ifstream f(args.labels);
    for (std::string line; std::getline(f, line);) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      require(examples::decode_utf8(line) == line, "Expected UTF-8 labels");
      labels.push_back(line);
    }
    require(f.eof() && labels.size() == size_t(logits.size(1)),
            "Expected one label per class");
  }
  for (int i = 0; i < shape[0]; ++i) {
    if (shape[0] > 1) std::cout << "image=" << i << '\n';
    show(logits.const_data_ptr<float>() + i * logits.size(1), logits.size(1),
         labels);
  }
  return 0;
} catch (const std::exception& ex) {
  std::cerr << ex.what() << '\n';
  return 1;
}
