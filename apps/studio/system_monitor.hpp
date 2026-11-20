#pragma once

#include <cstdint>
#include <memory>
#include <optional>

namespace neuroslam::studio {

/// Resource use of this process, sampled on demand (about once a second).
struct SystemSample {
  double cpu_percent = 0.0;          // of all logical cores
  double working_set_mb = 0.0;
  double private_mb = 0.0;
  std::optional<double> gpu_percent;  // busiest GPU engine type, summed over this process's engines
  std::optional<double> gpu_memory_mb;  // dedicated + shared video memory used by this process
};

/// CPU time from GetProcessTimes, memory from GetProcessMemoryInfo, GPU
/// utilization from the "GPU Engine" performance counters (as Task Manager)
/// and video memory from DXGI. GPU fields stay empty where unavailable.
class SystemMonitor {
 public:
  SystemMonitor();
  ~SystemMonitor();
  SystemMonitor(const SystemMonitor&) = delete;
  SystemMonitor& operator=(const SystemMonitor&) = delete;

  SystemSample sample();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace neuroslam::studio
