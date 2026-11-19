#pragma once

#include <chrono>
#include <cstddef>
#include <vector>

namespace neuroslam {

/// Wall-clock timer for measuring one pipeline stage.
class Stopwatch {
 public:
  Stopwatch() : start_(std::chrono::steady_clock::now()) {}
  double elapsedMs() const {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count();
  }

 private:
  std::chrono::steady_clock::time_point start_;
};

/// Collects durations (milliseconds) of one stage and summarizes them.
class LatencyStats {
 public:
  void add(double ms) { samples_.push_back(ms); }
  std::size_t count() const { return samples_.size(); }
  double mean() const;
  /// Nearest-rank percentile, p in [0, 100]. Returns 0 when empty.
  double percentile(double p) const;

 private:
  std::vector<double> samples_;
};

}  // namespace neuroslam
