// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#include "batch.h"

#include <cassert>
#include <functional>
#include <string_view>

namespace {
using namespace std::chrono_literals;
enum Status { Ok, Missing, Busy, Submission, Expired, Failure };
struct Clock {
  inline static std::chrono::microseconds elapsed{};
  static auto now() {
    return std::chrono::time_point<Clock, std::chrono::microseconds>(elapsed);
  }
};
struct Info {
  Status status;
};
struct Fake {
  Status fault;
  std::function<void(Info)> callback;
  size_t requested = 0;
  std::chrono::microseconds wait_time{};
  Status wait_for_async_ready(std::chrono::milliseconds, size_t n) {
    Clock::elapsed += 1450us;
    requested = n;
    return fault == Busy ? Busy : Ok;
  }
  struct Job {
    Fake* owner;
    explicit operator bool() const { return status() == Ok; }
    Status status() const {
      return owner->fault == Submission ? Submission : Ok;
    }
    Job* operator->() { return this; }
    Status wait(std::chrono::milliseconds timeout) {
      assert(timeout <= 1000ms);
      if (owner->wait_time.count()) assert(timeout == 1ms);
      Clock::elapsed += owner->wait_time;
      if (owner->fault == Expired) return Expired;
      if (owner->fault != Missing) owner->callback({owner->fault});
      return Ok;
    }
  };
  Job run_async(int, std::function<void(Info)> fn) {
    assert(requested == 1);
    callback = std::move(fn);
    return {this};
  }
  Job run_async(const std::vector<int>& frames, std::function<void(Info)> fn) {
    assert(requested > 1 && requested == frames.size());
    callback = std::move(fn);
    return {this};
  }
};
}  // namespace

int main() {
  for (size_t count : {1, 4}) {
    for (auto fault : {Ok, Busy, Submission, Expired, Failure, Missing}) {
      Fake model{fault, {}};
      const char* stage = nullptr;
      auto status = eth::run_batch<Clock>(model, std::vector<int>(count),
                                          1000ms, Ok, Missing, Expired, stage);
      assert(status == fault);
      if (fault == Failure) assert(std::string_view(stage) == "completion");
      if (fault == Expired) model.callback({Failure});  // Delayed callback.
    }
    for (auto wait : {500us, 800us}) {
      Fake model{Ok, {}, 0, wait};
      const char* stage = nullptr;
      auto status = eth::run_batch<Clock>(model, std::vector<int>(count), 2ms,
                                          Ok, Missing, Expired, stage);
      assert(status == (wait == 500us ? Ok : Expired));
    }
  }
}
