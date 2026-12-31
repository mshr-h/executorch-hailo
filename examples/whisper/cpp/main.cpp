// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

// Multilingual Tiny/Base with a shared CPU decoder and selectable encoder.
#include <dlfcn.h>
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch_hailo/delegate.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../../utf8.h"
#include "whisper_decoder.h"
#include "whisper_io.h"
#include "whisper_kernel.h"
#include "whisper_mel.h"

namespace {
namespace rt = executorch::runtime;
namespace ext = executorch::extension;
using Type = executorch::aten::ScalarType;
using whisper::kEnd;

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

// The Module owns the constant tensors for the lifetime of the session.
struct Assets {
  int frames, lang;
  whisper::LogMel mel;
  const int32_t* offsets;
  const char* bytes;
};

Assets load_assets(ext::Module& model, const std::string& language) {
  auto assets = model.execute("whisper_assets");
  check(assets.ok() && assets->size() == 4,
        "Rebuild the Whisper PTE with python -m examples.whisper pack");
  for (auto& e : *assets) check(e.isTensor(), "Invalid assets");
  auto meta = model.method_meta("encoder");
  check(meta.ok() && meta->num_inputs() == 1, "Missing Whisper encoder");
  auto info = meta->input_tensor_meta(0);
  check(info.ok() && info->scalar_type() == Type::Float &&
            info->sizes().size() == 4 && info->sizes()[0] == 1 &&
            info->sizes()[1] == 1 && info->sizes()[3] == 80,
        "Bad encoder input");
  const int frames = info->sizes()[2];
  check(frames == 500 || frames == 1000, "Expected multilingual Tiny or Base");
  auto asset = [&](int i, Type type, int count) {
    auto t = assets->at(i).toTensor();
    check(t.scalar_type() == type && (count == 0 || t.numel() == count),
          "Invalid Whisper constant");
    return t;
  };
  const float* filters =
      asset(0, Type::Float, 80 * 201).const_data_ptr<float>();
  const auto* offsets = asset(1, Type::Int, kEnd + 1).const_data_ptr<int32_t>();
  auto pieces = asset(2, Type::Byte, 0), langs = asset(3, Type::Byte, 0);
  const auto* bytes = reinterpret_cast<const char*>(pieces.const_data_ptr());
  std::istringstream codes(std::string(
      reinterpret_cast<const char*>(langs.const_data_ptr()), langs.numel()));
  std::set<std::string> seen;
  int lang = -1, token = 50259;
  std::string code;
  while (codes >> code) {
    check((code.size() == 2 || code.size() == 3) &&
              std::all_of(code.begin(), code.end(),
                          [](char c) { return c >= 'a' && c <= 'z'; }) &&
              seen.insert(code).second,
          "Invalid Whisper language table");
    if (code == language) lang = token;
    ++token;
  }
  check(seen.size() == 99, "Invalid Whisper language table");
  check(lang >= 0, "Unknown language code");
  check(offsets[0] == 0 && offsets[kEnd] == pieces.numel() &&
            std::is_sorted(offsets, offsets + kEnd + 1),
        "Invalid Whisper vocabulary");
  return {frames, lang, whisper::LogMel(filters), offsets, bytes};
}

struct Transcript {
  std::vector<int> ids, stops, decisions;
  std::string text;
};

struct Options {
  std::string language = "ja";
  bool json = false;
  int max_tokens = whisper::kDefaultTokens;
};

Transcript transcribe(ext::Module& model, const Assets& assets,
                      std::istream& wav, int limit) {
  Transcript m;
  const int frames = assets.frames;
  whisper::WavReader reader(wav);
  int32_t options[] = {assets.lang, limit};
  auto control = ext::make_tensor_ptr({2}, options);
  while (true) {
    auto samples = reader.next(frames * 160);
    if (samples.empty()) break;
    if (std::all_of(samples.begin(), samples.end(),
                    [](double x) { return x == 0; }))
      continue;
    auto input = assets.mel(samples.data(), samples.size(), frames);
    auto chunk = ext::make_tensor_ptr({1, 1, frames, 80}, input.data());
    auto result = model.execute("encoder", std::vector<rt::EValue>{*chunk});
    check(result.ok() && result->size() == 1 && result->at(0).isTensor(),
          "Encoder failed");
    // Module methods can share arenas. Preserve features across method calls.
    auto features = ext::clone_tensor_ptr(result->at(0).toTensor());
    auto outputs = model.execute("text_decoder",
                                 std::vector<rt::EValue>{*features, *control});
    check(outputs.ok() && outputs->size() == 1 && outputs->at(0).isTensor(),
          "CPU decoder failed");
    const auto t = outputs->at(0).toTensor();
    check(t.scalar_type() == Type::Int && t.numel() == whisper::kResultSize,
          "Bad decoder output");
    const auto* ids = t.const_data_ptr<int32_t>();
    check(ids[0] >= 0 && ids[0] <= limit && ids[1] >= 0 && ids[1] <= 2 &&
              ids[2] > 0 && ids[2] <= limit,
          "Bad decoder counts");
    m.stops.push_back(ids[1]);
    m.decisions.push_back(ids[2]);
    std::string bytes;
    for (int i = 0; i < ids[0]; ++i) {
      const int id = ids[3 + i];
      check(id >= 0 && id < kEnd, "Invalid text token");
      m.ids.push_back(id);
      bytes.append(assets.bytes + assets.offsets[id],
                   assets.offsets[id + 1] - assets.offsets[id]);
    }
    m.text += examples::decode_utf8(bytes);
    if (ids[1] == int(whisper::Stop::End)) m.ids.push_back(kEnd);
  }
  return m;
}

int positive(std::string_view s) {
  int value;
  auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), value);
  check(error == std::errc{} && end == s.data() + s.size() && value > 0,
        "Expected a positive integer");
  return value;
}

Options parse(int argc, char** argv) {
  Options opts;
  int i = 3;
  if (i < argc && argv[i][0] != '-') opts.language = argv[i++];
  while (i < argc) {
    const std::string_view flag(argv[i++]);
    if (flag == "--max-tokens" && i < argc) {
      opts.max_tokens = positive(argv[i++]);
      check(opts.max_tokens <= whisper::kMaxTokens,
            "--max-tokens must be in 1..444");
    } else if (flag == "--json") {
      opts.json = true;
    } else
      throw std::invalid_argument("Unknown or incomplete option " +
                                  std::string(flag));
  }
  return opts;
}

template <typename T>
void print_array(const std::vector<T>& data) {
  std::cout << '[';
  for (size_t i = 0; i < data.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << data[i];
  }
  std::cout << ']';
}

// Keep the handle alive for the lifetime of the runtime registry. A CPU
// transcription must work even if the Hailo SDK is absent.
void load_delegate() {
  const auto* path = std::getenv("EXECUTORCH_HAILO_LIBRARY");
  void* handle = dlopen(path && *path ? path : "libexecutorch_hailo.so",
                        RTLD_NOW | RTLD_LOCAL);
  if (!handle) throw std::runtime_error(dlerror());
  auto version = reinterpret_cast<const char* (*)()>(
      dlsym(handle, "et_hailo_sdk_version"));
  auto init = reinterpret_cast<int (*)()>(dlsym(handle, "et_hailo_register"));
  auto abi =
      reinterpret_cast<unsigned (*)()>(dlsym(handle, "et_hailo_abi_version"));
  auto release =
      reinterpret_cast<const char* (*)()>(dlsym(handle, "et_hailo_version"));
  check(abi && abi() == ET_HAILO_ABI_VERSION && release &&
            std::string_view(release()) == ETH_VERSION && version && init &&
            std::string_view(version()) == ETH_SDK_VERSION,
        "Expected a matching Hailo delegate");
  check(init() == 0, "HailoDelegate registration failed");
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc < 3) {
    std::cerr << "Usage: hailo-whisper MODEL.pte AUDIO.wav [LANGUAGE] "
                 "[--max-tokens N] [--json]\n";
    return argc == 2 && std::string(argv[1]) == "--help" ? 0 : 2;
  }
  auto opts = parse(argc, argv);
  rt::runtime_init();
  check(et_whisper_register() == 0, "CPU decoder registration failed");
  ext::Module model(argv[1], ext::Module::LoadMode::Mmap);
  check(model.load() == rt::Error::Ok, "Cannot load PTE");
  auto meta = model.method_meta("encoder");
  check(meta.ok(), "Missing Whisper encoder");
  if (meta->uses_backend("HailoDelegate")) {
    load_delegate();
  } else if (meta->uses_backend("XnnpackBackend")) {
#ifndef ETH_WHISPER_XNNPACK
    throw std::runtime_error(
        "Rebuild hailo-whisper using an ExecuTorch SDK with XNNPACK");
#endif
  } else {
    throw std::runtime_error("Unsupported encoder backend");
  }
  auto assets = load_assets(model, opts.language);
  check(model.load_method("encoder") == rt::Error::Ok, "Cannot load encoder");
  check(model.load_method("text_decoder") == rt::Error::Ok,
        "Cannot load decoder");
  std::ifstream wav(argv[2], std::ios::binary);
  const auto result = transcribe(model, assets, wav, opts.max_tokens);
  if (opts.json) {
    std::cout << R"({"tokens":)";
    print_array(result.ids);
    std::cout << R"(,"stops":)";
    print_array(result.stops);
    std::cout << R"(,"decisions":)";
    print_array(result.decisions);
    std::cout << "}\n";
  } else {
    std::cout << result.text << '\n';
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
