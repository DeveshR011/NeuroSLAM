#pragma once

#include <optional>

namespace neuroslam::app {

/// Memory of this process (Windows): working set and its peak from
/// GetProcessMemoryInfo, and the video memory it uses (dedicated + shared,
/// all hardware adapters) from DXGI. Video memory is empty where DXGI is
/// unavailable.
struct ResourceUsage {
  double working_set_mb = 0.0;
  double peak_working_set_mb = 0.0;
  std::optional<double> gpu_memory_mb;
};

ResourceUsage sampleResourceUsage();

}  // namespace neuroslam::app
