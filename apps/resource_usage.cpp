#include "resource_usage.hpp"

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <psapi.h>
#include <wrl/client.h>

#pragma comment(lib, "dxgi.lib")

namespace neuroslam::app {

ResourceUsage sampleResourceUsage() {
  constexpr double kMb = 1024.0 * 1024.0;
  ResourceUsage usage;
  PROCESS_MEMORY_COUNTERS memory{};
  if (GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory))) {
    usage.working_set_mb = static_cast<double>(memory.WorkingSetSize) / kMb;
    usage.peak_working_set_mb = static_cast<double>(memory.PeakWorkingSetSize) / kMb;
  }

  // Same query as the studio's system monitor: this process's current usage
  // in each hardware adapter's local and non-local segment groups.
  Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
  if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return usage;
  double bytes = 0.0;
  bool any = false;
  Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
  for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
    DXGI_ADAPTER_DESC1 desc;
    Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter3;
    if (FAILED(adapter->GetDesc1(&desc)) || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) || FAILED(adapter.As(&adapter3))) {
      continue;
    }
    for (const auto group : {DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL}) {
      DXGI_QUERY_VIDEO_MEMORY_INFO info;
      if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, group, &info))) {
        bytes += static_cast<double>(info.CurrentUsage);
        any = true;
      }
    }
  }
  if (any) usage.gpu_memory_mb = bytes / kMb;
  return usage;
}

}  // namespace neuroslam::app
