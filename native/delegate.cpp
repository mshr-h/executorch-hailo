// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#include "executorch_hailo/delegate.h"

#include <executorch/runtime/backend/interface.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <hailo/hailort.hpp>
#include <string>
#include <vector>

#include "batch.h"
#include "metadata.h"
#include "transfer.h"

namespace {
namespace et = executorch::runtime;
using et::Error;
using et::EValue;
using et::Span;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using Args = Span<EValue*>;
using Scratch = Span<const Span<uint8_t>>;

Error failed(const char* stage, hailo_status status) {
  std::fprintf(stderr, "HailoDelegate %s failed (%d) %s\n", stage, int(status),
               hailo_get_status_message(status));
  return Error::AccessFailed;
}

struct Port {
  std::string name;
  unsigned h, w, c;
  size_t bytes;
  bool flat = false;
  unsigned classes = 0, limit = 0;
  bool channels_last = false;
  bool direct = false;
  bool compatible() const {
    return flat || channels_last ||
           (!classes && (c == 1 || (w == 1 && h == 1)));
  }
};

bool matches(const Tensor& t, ScalarType type,
             std::initializer_list<unsigned> shape) {
  if (t.scalar_type() != type ||
      t.dim() != static_cast<ssize_t>(shape.size()) || !t.const_data_ptr())
    return false;
  const auto address = reinterpret_cast<uintptr_t>(t.const_data_ptr());
  if ((type == ScalarType::Float && address % alignof(float)) ||
      (type == ScalarType::Long && address % alignof(int64_t)))
    return false;
  size_t stride = 1;
  for (auto i = t.dim(); i-- > 0;) {
    if (t.size(i) != shape.begin()[i] ||
        t.strides()[i] != static_cast<ssize_t>(stride))
      return false;
    stride *= t.size(i);
  }
  return t.nbytes() == stride * t.element_size();
}

using Clock = std::chrono::steady_clock;
thread_local bool profiling = false;
thread_local et_hailo_profile stats{};

uint64_t ns(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
      .count();
}

// A session owns the configured model. Frame storage belongs to ExecuTorch.
// Destruction order matters: bindings and configuration must die before
// VDevice.
class Session {
  std::shared_ptr<hailort::VDevice> device_;
  hailort::ConfiguredInferModel configured_;
  std::vector<hailort::ConfiguredInferModel::Bindings> bindings_;
  unsigned batch_ = 1;
  size_t num_inputs_ = 1;
  std::vector<Port> ports_;
  std::vector<uint8_t*> frames_;
  bool quantized_ = false, direct_io_ = true;
  size_t page_ = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
  std::chrono::milliseconds timeout_{10000};
  bool stopped_ = false;

  Error add_port(hailort::InferModel::InferStream stream,
                 const eth::Descriptor& spec) {
    const auto layout = spec.layout;
    const auto& dims = spec.shape;
    using eth::Layout;
    if (quantized_ && stream.format().type != HAILO_FORMAT_TYPE_UINT8)
      return Error::DelegateInvalidCompatibility;
    stream.set_format_type(quantized_ ? HAILO_FORMAT_TYPE_UINT8
                                      : HAILO_FORMAT_TYPE_FLOAT32);
    const size_t itemsize = quantized_ ? 1 : sizeof(float);
    const auto order = stream.format().order;
    const size_t bytes = stream.get_frame_size();
    if (bytes == 0 || eth::frame_stride(bytes, page_) > (1u << 30) / batch_)
      return Error::InvalidProgram;
    if (layout == Layout::Nms) {
      if (!stream.is_nms() || order != HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS)
        return Error::DelegateInvalidCompatibility;
      auto shape = stream.get_nms_shape();
      if (!shape) return failed("NMS shape", shape.status());
      const auto classes = shape->number_of_classes,
                 limit = shape->max_bboxes_per_class;
      if (classes != spec.classes || limit != dims[1] ||
          static_cast<size_t>(classes) * (1 + 5 * limit) * sizeof(float) !=
              bytes)
        return Error::InvalidProgram;
      ports_.push_back({stream.name(), 0, 0, 0, bytes, false, classes, limit});
    } else {
      const bool flat = layout == Layout::Nc;
      const bool fcr = layout == Layout::Fcr;
      const bool channels_last = fcr || layout == Layout::Nhwc;
      // Rank-four activations can be FCR between two compiled regions.
      // HailoRT exposes the same host-side HWC order for FCR and NHWC.
      const bool supported_order = order == HAILO_FORMAT_ORDER_NHWC ||
                                   (flat ? order == HAILO_FORMAT_ORDER_NC
                                         : order == HAILO_FORMAT_ORDER_FCR);
      if (stream.is_nms() || !supported_order ||
          (!flat && !channels_last && layout != Layout::Nchw))
        return Error::DelegateInvalidCompatibility;
      auto [h, w, c] = stream.shape();
      if (!h || !w || !c || (flat && (h != 1 || w != 1)) ||
          size_t(h) * w > bytes / itemsize ||
          size_t(h) * w * c != bytes / itemsize || bytes % itemsize)
        return Error::InvalidProgram;
      if (flat            ? dims[1] != c
          : channels_last ? dims[1] != h || dims[2] != w || dims[3] != c
                          : dims[1] != c || dims[2] != h || dims[3] != w)
        return Error::DelegateInvalidCompatibility;
      ports_.push_back(
          {stream.name(), h, w, c, bytes, flat, 0, 0, channels_last});
    }
    return Error::Ok;
  }

  void stop() {
    // Drain the pipeline before the planner can reuse scratch pages.
    stopped_ = true;
    auto status = configured_.shutdown();
    if (status != HAILO_SUCCESS) failed("shutdown", status);
  }

  bool validate(Args args) const {
    if (args.size() != ports_.size() + (ports_.back().classes != 0))
      return false;
    for (auto* v : args)
      if (!v || !v->isTensor()) return false;
    for (size_t i = 0; i < ports_.size(); ++i) {
      const auto& p = ports_[i];
      const auto& t = args[i]->toTensor();
      if (p.classes)
        return matches(t, ScalarType::Float, {batch_, p.limit, 6}) &&
               matches(args[i + 1]->toTensor(), ScalarType::Long, {batch_});
      const auto type = quantized_ ? ScalarType::Byte : ScalarType::Float;
      if (p.channels_last) {
        if (!matches(t, type, {batch_, p.h, p.w, p.c})) return false;
      } else if (p.flat ? !matches(t, type, {batch_, p.c})
                        : !matches(t, type, {batch_, p.c, p.h, p.w}))
        return false;
    }
    return true;
  }

 public:
  Error configure(et::BackendInitContext& context, et::FreeableBuffer& data,
                  const eth::Metadata& meta) {
    if (page_ > meta.page_size || !page_) {
      std::fprintf(stderr,
                   "HailoDelegate page size exceeds scratch plan. Repack for "
                   "this target.\n");
      return Error::DelegateInvalidCompatibility;
    }
    quantized_ = meta.quantized;
    batch_ = meta.batch;
    num_inputs_ = meta.inputs;
    for (const auto& option : context.runtime_specs()) {
      const auto* ms = std::get_if<int>(&option.value);
      if (std::strcmp(option.key, "timeout_ms") == 0 && ms && *ms > 0)
        timeout_ = std::chrono::milliseconds(*ms);
      else if (std::strcmp(option.key, "direct_io") == 0 && ms &&
               (*ms == 0 || *ms == 1))
        direct_io_ = *ms != 0;
      else
        return Error::InvalidArgument;
    }
    hailo_vdevice_params_t params{};
    auto status = hailo_init_vdevice_params(&params);
    if (status != HAILO_SUCCESS) return failed("device parameters", status);
    params.scheduling_algorithm = HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN;
    params.group_id = "executorch_hailo";
    auto device = hailort::VDevice::create_shared(params);
    if (!device) return failed("device", device.status());
    device_ = device.release();
    // Keep the InferModel and its private HEF copy only during configuration.
    auto created = device_->create_infer_model(
        hailort::MemoryView(const_cast<void*>(data.data()), data.size()));
    if (!created) return failed("HEF", created.status());
    auto model = created.release();
    auto arch = model->hef().get_hef_device_arch();
    if (!arch) return failed("HEF architecture", arch.status());
    if (*arch != HAILO_ARCH_HAILO8L) {
      auto name = hailort::Hef::device_arch_to_string(*arch);
      std::fprintf(stderr,
                   "HailoDelegate expected a HAILO8L HEF, got %s (%d)\n",
                   name ? name->c_str() : "unknown", int(*arch));
      return Error::DelegateInvalidCompatibility;
    }
    if (num_inputs_ != model->inputs().size() ||
        meta.ports.size() != num_inputs_ + model->outputs().size())
      return Error::InvalidProgram;
    for (const auto& spec : meta.ports) {
      const bool input = ports_.size() < num_inputs_;
      // An unnamed port can only designate the sole image input or NMS output.
      if (spec.name.empty()) {
        auto error = add_port(
            input ? model->inputs().front() : model->outputs().front(), spec);
        if (error != Error::Ok) return error;
      } else {
        auto stream =
            input ? model->input(spec.name) : model->output(spec.name);
        if (!stream) return failed("named stream", stream.status());
        auto error = add_port(stream.release(), spec);
        if (error != Error::Ok) return error;
      }
    }
    if (batch_ > 1) model->set_batch_size(batch_);
    auto configured = model->configure();
    if (!configured) return failed("configure", configured.status());
    configured_ = configured.release();
    auto queue = configured_.get_async_queue_size();
    if (!queue) return failed("queue size", queue.status());
    if (*queue < batch_)
      return failed("batch exceeds queue", HAILO_QUEUE_IS_FULL);
    bindings_.reserve(batch_);
    for (unsigned b = 0; b < batch_; ++b) {
      auto binding = configured_.create_bindings();
      if (!binding) return failed("create bindings", binding.status());
      bindings_.push_back(binding.release());
    }
    frames_.resize(ports_.size());
    return Error::Ok;
  }

  Error run(Scratch scratch, Args args) {
    if (stopped_) return Error::InvalidState;
    if (!validate(args) || scratch.size() != ports_.size())
      return Error::InvalidArgument;
    const auto start = profiling ? Clock::now() : Clock::time_point{};
    for (size_t i = 0; i < ports_.size(); ++i) {
      auto& p = ports_[i];
      const auto& tensor = args[i]->toTensor();
      const size_t stride = eth::frame_stride(p.bytes, page_);
      p.direct = direct_io_ && p.compatible() &&
                 eth::direct_frame(tensor.const_data_ptr(), p.bytes, page_);
      // HailoRT uses MemoryView for both read-only inputs and writable outputs.
      auto* data =
          p.direct ? static_cast<uint8_t*>(tensor.mutable_data_ptr())
                   : eth::aligned_buffer(scratch[i].data(), scratch[i].size(),
                                         stride * batch_, page_);
      if (!data) return Error::DelegateMemoryAllocationFailed;
      if (data != frames_[i]) {
        frames_[i] = nullptr;
        for (unsigned b = 0; b < batch_; ++b) {
          auto binding = i < num_inputs_ ? bindings_[b].input(p.name)
                                         : bindings_[b].output(p.name);
          if (!binding) return failed("binding", binding.status());
          auto status = binding->set_buffer(
              hailort::MemoryView(data + b * stride, p.bytes));
          if (status != HAILO_SUCCESS) return failed("set buffer", status);
        }
        frames_[i] = data;
      }
      if (p.direct || i >= num_inputs_) continue;
      auto* src = static_cast<const uint8_t*>(tensor.const_data_ptr());
      for (unsigned b = 0; b < batch_; ++b) {
        auto* frame = src + b * p.bytes;
        auto* dst = data + b * stride;
        if (p.compatible())
          std::memcpy(dst, frame, p.bytes);
        else
          eth::interleave(reinterpret_cast<const float*>(frame),
                          reinterpret_cast<float*>(dst), size_t(p.h) * p.w,
                          p.c);
      }
    }
    const auto submitted = profiling ? Clock::now() : Clock::time_point{};
    const char* stage = "inference";
    try {
      auto status =
          eth::run_batch(configured_, bindings_, timeout_, HAILO_SUCCESS,
                         HAILO_INTERNAL_FAILURE, HAILO_TIMEOUT, stage);
      if (status != HAILO_SUCCESS) {
        stop();
        return failed(stage, status);
      }
    } catch (...) {
      stop();
      throw;
    }
    const auto complete = profiling ? Clock::now() : Clock::time_point{};
    for (size_t i = num_inputs_; i < ports_.size(); ++i) {
      const auto& p = ports_[i];
      if (p.direct) continue;
      auto* dst = static_cast<uint8_t*>(args[i]->toTensor().mutable_data_ptr());
      auto* counts = p.classes
                         ? args[i + 1]->toTensor().mutable_data_ptr<int64_t>()
                         : nullptr;
      const size_t stride = eth::frame_stride(p.bytes, page_);
      for (unsigned b = 0; b < batch_; ++b) {
        const auto* frame = frames_[i] + b * stride;
        if (p.classes) {
          if (!eth::unpack(reinterpret_cast<const float*>(frame),
                           p.bytes / sizeof(float), p.classes, p.limit,
                           ports_[0].w, ports_[0].h,
                           reinterpret_cast<float*>(dst) + b * 6 * p.limit,
                           counts[b]))
            return Error::InvalidExternalData;
        } else if (p.compatible())
          std::memcpy(dst + b * p.bytes, frame, p.bytes);
        else
          eth::planar(reinterpret_cast<const float*>(frame),
                      reinterpret_cast<float*>(dst + b * p.bytes),
                      size_t(p.h) * p.w, p.c);
      }
    }
    if (profiling) {
      ++stats.calls;
      stats.frames += batch_;
      stats.input_ns += ns(start, submitted);
      stats.inference_ns += ns(submitted, complete);
      stats.output_ns += ns(complete, Clock::now());
      for (size_t i = 0; i < ports_.size(); ++i) {
        const auto& p = ports_[i];
        const auto bytes = p.bytes * batch_;
        (i < num_inputs_ ? stats.input_bytes : stats.output_bytes) += bytes;
        if (p.direct)
          (i < num_inputs_ ? stats.direct_input_bytes
                           : stats.direct_output_bytes) += bytes;
      }
    }
    return Error::Ok;
  }
};

class Backend final : public et::BackendInterface {
 public:
  bool is_available() const override {
    auto devices = hailort::Device::scan();
    return devices && !devices->empty();
  }

  et::Result<void*> init(et::BackendInitContext& context,
                         et::FreeableBuffer* processed,
                         et::ArrayRef<et::CompileSpec> specs) const override
      try {
    const auto* map = context.get_named_data_map();
    if (!map || !processed) return Error::InvalidProgram;
    eth::Metadata meta;
    if (specs.size() || !meta.parse(processed->data(), processed->size())) {
      std::fprintf(stderr,
                   "HailoDelegate invalid metadata or unsupported format. "
                   "Repack the HEF.\n");
      return Error::DelegateInvalidCompatibility;
    }
    auto data = map->get_data(meta.key);
    if (!data.ok()) return data.error();
    if (!eth::checksum(data->data(), data->size(), meta.digest.data())) {
      std::fprintf(stderr, "HailoDelegate embedded HEF checksum mismatch\n");
      return Error::InvalidExternalData;
    }
    auto session = std::make_unique<Session>();
    auto error = session->configure(context, *data, meta);
    if (error != Error::Ok) return error;
    return static_cast<void*>(session.release());
  } catch (const std::bad_alloc&) {
    return Error::DelegateMemoryAllocationFailed;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "HailoDelegate init failed %s\n", e.what());
    return Error::Internal;
  }

  Error execute(et::BackendExecutionContext& context, void* handle,
                Args args) const override try {
    if (!handle) return Error::DelegateInvalidHandle;
    return static_cast<Session*>(handle)->run(context.scratch_buffers(), args);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "HailoDelegate execution failed %s\n", e.what());
    return Error::Internal;
  }

  void destroy(void* handle) const override {
    delete static_cast<Session*>(handle);
  }
};
}  // namespace

extern "C" int et_hailo_register() {
  hailo_version_t version{};
  if (hailo_get_library_version(&version) != HAILO_SUCCESS ||
      version.major != HAILORT_MAJOR_VERSION ||
      version.minor != HAILORT_MINOR_VERSION ||
      version.revision != HAILORT_REVISION_VERSION)
    return static_cast<int>(Error::DelegateInvalidCompatibility);
  static Backend backend;
  static const auto result = et::register_backend({"HailoDelegate", &backend});
  return static_cast<int>(result);
}

extern "C" const char* et_hailo_sdk_version() { return ETH_SDK_VERSION; }
extern "C" unsigned et_hailo_abi_version() { return ET_HAILO_ABI_VERSION; }
extern "C" const char* et_hailo_version() { return ETH_VERSION; }
extern "C" const char* et_hailo_hailort_version() {
  static const auto value = [] {
    std::array<char, 40> result{};
    hailo_version_t v{};
    if (hailo_get_library_version(&v) == HAILO_SUCCESS)
      std::snprintf(result.data(), result.size(), "%u.%u.%u", v.major, v.minor,
                    v.revision);
    return result;
  }();
  return value.data();
}

extern "C" int et_hailo_profile_begin() {
  if (profiling) return 1;
  stats = {};
  profiling = true;
  return 0;
}

extern "C" int et_hailo_profile_end(et_hailo_profile* result) {
  if (!profiling || !result) return 1;
  *result = stats;
  profiling = false;
  return 0;
}
