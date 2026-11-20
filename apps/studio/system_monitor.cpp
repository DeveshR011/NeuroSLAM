#include "system_monitor.hpp"

#include <algorithm>
#include <chrono>
#include <map>
#include <string>
#include <vector>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <dxgi1_4.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <psapi.h>
#include <wrl/client.h>

#pragma comment(lib, "pdh.lib")
#pragma comment(lib, "dxgi.lib")

namespace neuroslam::studio {
namespace {

std::uint64_t fileTimeTicks(const FILETIME& t) {
  return (static_cast<std::uint64_t>(t.dwHighDateTime) << 32) | t.dwLowDateTime;
}

}  // namespace

struct SystemMonitor::Impl {
  using Clock = std::chrono::steady_clock;

  HANDLE process = GetCurrentProcess();
  DWORD cores = 1;
  Clock::time_point last_wall;
  std::uint64_t last_cpu_ticks = 0;  // 100 ns units

  PDH_HQUERY query = nullptr;
  PDH_HCOUNTER gpu_counter = nullptr;
  std::vector<Microsoft::WRL::ComPtr<IDXGIAdapter3>> adapters;

  Impl() {
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    cores = std::max<DWORD>(1, info.dwNumberOfProcessors);
    last_wall = Clock::now();
    last_cpu_ticks = cpuTicks();

    // Per-engine counters of this process; the wildcard also picks up engines
    // that appear later (when DirectML starts).
    if (PdhOpenQueryW(nullptr, 0, &query) == ERROR_SUCCESS) {
      const std::wstring path =
          L"\\GPU Engine(pid_" + std::to_wstring(GetCurrentProcessId()) + L"_*)\\Utilization Percentage";
      if (PdhAddEnglishCounterW(query, path.c_str(), 0, &gpu_counter) != ERROR_SUCCESS) gpu_counter = nullptr;
      PdhCollectQueryData(query);
    }

    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
      Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
      for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc;
        Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter3;
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
            SUCCEEDED(adapter.As(&adapter3))) {
          adapters.push_back(adapter3);
        }
      }
    }
  }

  ~Impl() {
    if (query) PdhCloseQuery(query);
  }

  std::uint64_t cpuTicks() const {
    FILETIME creation, exit, kernel, user;
    if (!GetProcessTimes(process, &creation, &exit, &kernel, &user)) return 0;
    return fileTimeTicks(kernel) + fileTimeTicks(user);
  }

  std::optional<double> gpuPercent() {
    if (!query || !gpu_counter || PdhCollectQueryData(query) != ERROR_SUCCESS) return std::nullopt;
    DWORD bytes = 0, count = 0;
    if (PdhGetFormattedCounterArrayW(gpu_counter, PDH_FMT_DOUBLE, &bytes, &count, nullptr) != PDH_MORE_DATA) {
      return std::nullopt;  // no GPU engine used by this process yet
    }
    std::vector<unsigned char> buffer(bytes);
    auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buffer.data());
    if (PdhGetFormattedCounterArrayW(gpu_counter, PDH_FMT_DOUBLE, &bytes, &count, items) != ERROR_SUCCESS) {
      return std::nullopt;
    }
    // Instance names end in "_engtype_<type>"; Task Manager shows the busiest type.
    std::map<std::wstring, double> by_type;
    for (DWORD i = 0; i < count; ++i) {
      if (items[i].FmtValue.CStatus != PDH_CSTATUS_VALID_DATA) continue;
      const std::wstring name = items[i].szName;
      const auto pos = name.rfind(L"engtype_");
      by_type[pos == std::wstring::npos ? name : name.substr(pos)] += items[i].FmtValue.doubleValue;
    }
    double busiest = 0.0;
    for (const auto& [type, value] : by_type) busiest = std::max(busiest, value);
    return std::min(busiest, 100.0);
  }

  std::optional<double> gpuMemoryMb() const {
    if (adapters.empty()) return std::nullopt;
    double bytes = 0.0;
    for (const auto& adapter : adapters) {
      for (const auto group : {DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL}) {
        DXGI_QUERY_VIDEO_MEMORY_INFO info;
        if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, group, &info))) bytes += static_cast<double>(info.CurrentUsage);
      }
    }
    return bytes / (1024.0 * 1024.0);
  }
};

SystemMonitor::SystemMonitor() : impl_(std::make_unique<Impl>()) {}
SystemMonitor::~SystemMonitor() = default;

SystemSample SystemMonitor::sample() {
  SystemSample s;
  const auto now = Impl::Clock::now();
  const std::uint64_t ticks = impl_->cpuTicks();
  const double wall_ticks = std::chrono::duration<double>(now - impl_->last_wall).count() * 1e7;
  if (wall_ticks > 0) {
    s.cpu_percent = 100.0 * static_cast<double>(ticks - impl_->last_cpu_ticks) / (wall_ticks * impl_->cores);
  }
  impl_->last_wall = now;
  impl_->last_cpu_ticks = ticks;

  PROCESS_MEMORY_COUNTERS_EX memory{};
  if (GetProcessMemoryInfo(impl_->process, reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory), sizeof(memory))) {
    s.working_set_mb = static_cast<double>(memory.WorkingSetSize) / (1024.0 * 1024.0);
    s.private_mb = static_cast<double>(memory.PrivateUsage) / (1024.0 * 1024.0);
  }
  s.gpu_percent = impl_->gpuPercent();
  s.gpu_memory_mb = impl_->gpuMemoryMb();
  return s;
}

}  // namespace neuroslam::studio
