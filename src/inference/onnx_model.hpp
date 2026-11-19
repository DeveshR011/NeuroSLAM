#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace neuroslam {

enum class Device { Cpu, DirectML };

/// "cpu" or "dml". Throws std::invalid_argument otherwise.
Device parseDevice(std::string_view name);
const char* deviceName(Device device);

/// Wall-clock split of one model call, as recommended for ML pipelines:
/// L_total = L_preprocess + L_inference + L_postprocess.
struct InferenceTiming {
  double preprocess_ms = 0.0;
  double inference_ms = 0.0;
  double postprocess_ms = 0.0;
};

/// One ONNX Runtime session for a model with a single float input tensor.
/// DirectML runs on the high-performance DirectX 12 GPU (the discrete GPU on
/// hybrid laptops); outputs are returned in CPU memory either way.
class OnnxModel {
 public:
  using DimensionOverrides = std::vector<std::pair<std::string, std::int64_t>>;

  /// `fixed_dims` pins symbolic input dimensions, e.g. {{"height", 392}}.
  /// DirectML can only fuse and pre-compile the graph when every shape is
  /// static, so dynamic-shape exports should always be pinned for the GPU.
  OnnxModel(const std::filesystem::path& path, Device device, const DimensionOverrides& fixed_dims = {});

  /// Runs the model on `input` (NCHW, row-major) and returns all outputs in
  /// declaration order. `input` must outlive the call.
  std::vector<Ort::Value> run(std::vector<float>& input, const std::array<std::int64_t, 4>& shape);

  /// Input/output names, element types and shapes (-1 = dynamic).
  std::string describe() const;
  Device device() const { return device_; }

 private:
  Device device_;
  Ort::Session session_{nullptr};
  std::vector<std::string> input_names_, output_names_;
  Ort::MemoryInfo memory_info_{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
};

}  // namespace neuroslam
