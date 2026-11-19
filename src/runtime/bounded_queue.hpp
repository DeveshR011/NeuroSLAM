#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

namespace neuroslam {

enum class OverflowPolicy {
  Block,      // push waits for space: back-pressure to the producer
  DropOldest  // push discards the oldest item: the producer never waits
};

/// Thread-safe FIFO with a fixed capacity, for one stage handing work to the
/// next. close() ends the stream: pop() drains what is left and then returns
/// nullopt; push() on a closed queue returns false.
template <typename T>
class BoundedQueue {
 public:
  BoundedQueue(std::size_t capacity, OverflowPolicy policy) : capacity_(capacity), policy_(policy) {
    if (capacity == 0) throw std::invalid_argument("BoundedQueue: capacity must be > 0");
  }

  bool push(T item) {
    std::unique_lock lock(mutex_);
    if (policy_ == OverflowPolicy::Block) not_full_.wait(lock, [&] { return closed_ || items_.size() < capacity_; });
    if (closed_) return false;
    if (items_.size() == capacity_) {  // DropOldest only
      items_.pop_front();
      ++dropped_;
    }
    items_.push_back(std::move(item));
    ++pushed_;
    max_depth_ = std::max(max_depth_, items_.size());
    not_empty_.notify_one();
    return true;
  }

  std::optional<T> pop() {
    std::unique_lock lock(mutex_);
    not_empty_.wait(lock, [&] { return closed_ || !items_.empty(); });
    if (items_.empty()) return std::nullopt;
    T item = std::move(items_.front());
    items_.pop_front();
    not_full_.notify_one();
    return item;
  }

  void close() {
    {
      std::lock_guard lock(mutex_);
      closed_ = true;
    }
    not_empty_.notify_all();
    not_full_.notify_all();
  }

  std::size_t pushed() const { return locked([&] { return pushed_; }); }
  std::size_t dropped() const { return locked([&] { return dropped_; }); }
  std::size_t maxDepth() const { return locked([&] { return max_depth_; }); }
  std::size_t capacity() const { return capacity_; }

 private:
  template <typename F>
  auto locked(F f) const {
    std::lock_guard lock(mutex_);
    return f();
  }

  const std::size_t capacity_;
  const OverflowPolicy policy_;
  mutable std::mutex mutex_;
  std::condition_variable not_empty_, not_full_;
  std::deque<T> items_;
  bool closed_ = false;
  std::size_t pushed_ = 0, dropped_ = 0, max_depth_ = 0;
};

}  // namespace neuroslam
