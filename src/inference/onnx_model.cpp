#include "inference/onnx_model.hpp"

#include <atomic>
#include <mutex>
#include <sstream>
#include <stdexcept>

#ifdef NEUROSLAM_ORT_CUDA
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dml_provider_factory.h>
#endif

namespace neuroslam {
namespace {

std::atomic<int> g_threads{0};

#ifdef NEUROSLAM_ORT_CUDA
/// The CUDA execution provider loads the CUDA runtime, cuBLAS, cuFFT and cuDNN
/// DLLs by name. Put the directories fetch_deps.ps1 -Cuda installs them to
/// (under NEUROSLAM_CUDA_LIBS_DIR, set by CMake) in front of this process's PATH.
void addCudaLibrariesToPath() {
  static std::once_flag once;
  std::call_once(once, [] {
    std::wstring path;
    for (const char* lib : {"cuda_runtime", "cublas", "cufft", "cudnn"}) {
      path += (std::filesystem::path(NEUROSLAM_CUDA_LIBS_DIR) / lib / "bin").wstring() + L';';
    }
    const DWORD n = GetEnvironmentVariableW(L"PATH", nullptr, 0);
    if (n > 0) {
      std::wstring old(n, L'\0');
      old.resize(GetEnvironmentVariableW(L"PATH", old.data(), n));
      path += old;
    }
    SetEnvironmentVariableW(L"PATH", path.c_str());
  });
}
#endif

Ort::Env& environment() {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "NeuroSLAM");
  return env;
}

std::string shapeString(const Ort::ConstTensorTypeAndShapeInfo& info) {
  std::ostringstream s;
  s << '[';
  const auto shape = info.GetShape();
  const auto symbols = info.GetSymbolicDimensions();
  for (std::size_t i = 0; i < shape.size(); ++i) {
    s << (i ? "," : "");
    if (shape[i] < 0 && i < symbols.size() && symbols[i] && *symbols[i]) s << symbols[i];
    else s << shape[i];
  }
  s << "] type " << static_cast<int>(info.GetElementType());
  return s.str();
}

}  // namespace

Device parseDevice(std::string_view name) {
  if (name == "cpu") return Device::Cpu;
  if (name == "dml") return Device::DirectML;
  if (name == "cuda") return Device::Cuda;
  throw std::invalid_argument("unknown device '" + std::string(name) + "' (expected cpu, dml or cuda)");
}

const char* deviceName(Device device) {
  switch (device) {
    case Device::Cpu: return "cpu";
    case Device::DirectML: return "dml";
    case Device::Cuda: return "cuda";
  }
  return "?";
}

bool deviceInBuild(Device device) { return device == Device::Cpu || device == gpuDevice(); }

Device gpuDevice() {
#ifdef NEUROSLAM_ORT_CUDA
  return Device::Cuda;
#else
  return Device::DirectML;
#endif
}

void setInferenceThreads(int threads) {
  if (threads < 0) throw std::invalid_argument("setInferenceThreads: threads must be 0 (default) or positive");
  g_threads = threads;
}

int inferenceThreads() { return g_threads; }

OnnxModel::OnnxModel(const std::filesystem::path& path, Device device, const DimensionOverrides& fixed_dims)
    : device_(device) {
  if (!std::filesystem::exists(path)) throw std::runtime_error("model not found: " + path.string());

  Ort::SessionOptions options;
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  if (const int threads = g_threads; threads > 0) options.SetIntraOpNumThreads(threads);
  for (const auto& [name, value] : fixed_dims) options.AddFreeDimensionOverrideByName(name.c_str(), value);
  if (!deviceInBuild(device)) {
    throw Ort::Exception(std::string("this build's ONNX Runtime has no ") + deviceName(device) +
                             " execution provider (DirectML and CUDA are separate builds: CMake -DNEUROSLAM_ORT=" +
                             (device == Device::Cuda ? "cuda" : "directml") + ")",
                         ORT_NOT_IMPLEMENTED);
  }
#ifdef NEUROSLAM_ORT_CUDA
  if (device == Device::Cuda) {
    addCudaLibrariesToPath();
    OrtCUDAProviderOptions cuda{};  // GPU 0; ONNX Runtime's defaults otherwise
    options.AppendExecutionProvider_CUDA(cuda);
  }
#else
  if (device == Device::DirectML) {
    // Required by the DirectML execution provider.
    options.DisableMemPattern();
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    const OrtDmlApi* dml = nullptr;
    Ort::ThrowOnError(
        Ort::GetApi().GetExecutionProviderApi("DML", ORT_API_VERSION, reinterpret_cast<const void**>(&dml)));
    // Adapter 0 is the display GPU, which on hybrid laptops is the integrated
    // one. Ask DirectML for the high-performance discrete GPU instead.
    OrtDmlDeviceOptions device_options{OrtDmlPerformancePreference::HighPerformance, OrtDmlDeviceFilter::Gpu};
    Ort::ThrowOnError(dml->SessionOptionsAppendExecutionProvider_DML2(options, &device_options));
  }
#endif
  session_ = Ort::Session(environment(), path.c_str(), options);

  Ort::AllocatorWithDefaultOptions allocator;
  for (std::size_t i = 0; i < session_.GetInputCount(); ++i)
    input_names_.emplace_back(session_.GetInputNameAllocated(i, allocator).get());
  for (std::size_t i = 0; i < session_.GetOutputCount(); ++i)
    output_names_.emplace_back(session_.GetOutputNameAllocated(i, allocator).get());
  if (input_names_.empty()) throw std::runtime_error("model has no inputs: " + path.string());
}

std::vector<Ort::Value> OnnxModel::run(std::vector<float>& input, const std::array<std::int64_t, 4>& shape) {
  if (input_names_.size() != 1) throw std::logic_error("OnnxModel::run: the model has several inputs");
  return run({TensorInput{input.data(), input.size(), {shape.begin(), shape.end()}}});
}

std::vector<Ort::Value> OnnxModel::run(const std::vector<TensorInput>& inputs) {
  if (inputs.size() != input_names_.size()) throw std::invalid_argument("OnnxModel::run: wrong number of inputs");
  std::vector<Ort::Value> tensors;
  std::vector<const char*> in_names;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const TensorInput& in = inputs[i];
    tensors.push_back(
        Ort::Value::CreateTensor<float>(memory_info_, in.data, in.size, in.shape.data(), in.shape.size()));
    in_names.push_back(input_names_[i].c_str());
  }
  std::vector<const char*> out_names;
  for (const auto& n : output_names_) out_names.push_back(n.c_str());
  return session_.Run(Ort::RunOptions{nullptr}, in_names.data(), tensors.data(), tensors.size(), out_names.data(),
                      out_names.size());
}

std::string OnnxModel::describe() const {
  std::ostringstream s;
  for (std::size_t i = 0; i < input_names_.size(); ++i)
    s << "  in  " << input_names_[i] << ' ' << shapeString(session_.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo())
      << '\n';
  for (std::size_t i = 0; i < output_names_.size(); ++i)
    s << "  out " << output_names_[i] << ' '
      << shapeString(session_.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo()) << '\n';
  return s.str();
}

}  // namespace neuroslam
