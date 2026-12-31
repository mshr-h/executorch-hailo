// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <vector>

namespace eth {

// HailoRT's job wait reports callback delivery. Always check the separate
// completion status, even for one frame. The state can outlive a timeout.
template <class Clock = std::chrono::steady_clock, class Model, class Binding,
          class Status>
Status run_batch(Model& model, const std::vector<Binding>& bindings,
                 std::chrono::milliseconds timeout, Status success,
                 Status missing, Status expired, const char*& stage) {
  const auto deadline = Clock::now() + timeout;
  stage = "queue readiness";
  auto ready = model.wait_for_async_ready(timeout, bindings.size());
  if (ready != success) return ready;
  if (Clock::now() >= deadline) return expired;

  stage = "submission";
  auto status = std::make_shared<std::atomic<Status>>(missing);
  auto complete = [status](const auto& info) { status->store(info.status); };
  auto job = bindings.size() == 1 ? model.run_async(bindings.front(), complete)
                                  : model.run_async(bindings, complete);
  if (!job) return job.status();
  stage = "wait";
  const auto remaining =
      std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now());
  auto waited =
      job->wait(std::max(remaining, std::chrono::milliseconds::zero()));
  if (waited != success) return waited;
  // HailoRT accepts whole milliseconds, so the wait can outlast the budget.
  if (Clock::now() >= deadline) return expired;
  stage = "completion";
  return status->load();
}
}  // namespace eth
