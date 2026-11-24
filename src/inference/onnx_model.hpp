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

enum class Device { Cpu, DirectML, Cuda };

/// "cpu", "dml" or "cuda". Throws std::invalid_argument otherwise.
Device parseDevice(std::string_view name);
const char* deviceName(Device device);

/// ONNX Runtime comes in one GPU flavour per build: DirectML (any DirectX 12
/// GPU; the default) or CUDA (NVIDIA; CMake -DNEUROSLAM_ORT=cuda, preset
/// msvc-cuda). The CPU is always there. A session on a device the build lacks
/// throws Ort::Exception, like a device that is missing at run time.
bool deviceInBuild(Device device);
/// This build's GPU device: DirectML, or CUDA in a CUDA build.
Device gpuDevice();

/// CPU threads per operator (ONNX Runtime's intra-op pool) for sessions
/// created after the call; 0 (the default) leaves ONNX Runtime's choice,
/// one thread per physical core. It also applies to the nodes a DirectML
/// session runs on the CPU. Throws std::invalid_argument if negative.
void setInferenceThreads(int threads);
int inferenceThreads();

/// Wall-clock split of one model call, as recommended for ML pipelines:
/// L_total = L_preprocess + L_inference + L_postprocess.
struct InferenceTiming {
  double preprocess_ms = 0.0;
  double inference_ms = 0.0;
  double postprocess_ms = 0.0;
};

/// A float input tensor that the caller owns (row-major).
struct TensorInput {
  float* data = nullptr;
  std::size_t size = 0;
  std::vector<std::int64_t> shape;
};

/// One ONNX Runtime session for a model with float input tensors.
/// DirectML runs on the high-performance DirectX 12 GPU (the discrete GPU on
/// hybrid laptops), CUDA on NVIDIA GPU 0; outputs are returned in CPU memory
/// either way. DirectML allows only one Run at a time per session, so give
/// each thread its own model.
class OnnxModel {
 public:
  using DimensionOverrides = std::vector<std::pair<std::string, std::int64_t>>;

  /// `fixed_dims` pins symbolic input dimensions, e.g. {{"height", 392}}.
  /// DirectML can only fuse and pre-compile the graph when every shape is
  /// static, so dynamic-shape exports should always be pinned for the GPU.
  OnnxModel(const std::filesystem::path& path, Device device, const DimensionOverrides& fixed_dims = {});

  /// Runs a single-input model on `input` (NCHW, row-major) and returns all
  /// outputs in declaration order. `input` must outlive the call.
  std::vector<Ort::Value> run(std::vector<float>& input, const std::array<std::int64_t, 4>& shape);

  /// Runs the model with one tensor per input, in declaration order.
  std::vector<Ort::Value> run(const std::vector<TensorInput>& inputs);

  const std::vector<std::string>& inputNames() const { return input_names_; }
  const std::vector<std::string>& outputNames() const { return output_names_; }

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
