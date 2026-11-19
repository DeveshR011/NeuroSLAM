#include "inference/onnx_model.hpp"

#include <sstream>
#include <stdexcept>

#include <dml_provider_factory.h>

namespace neuroslam {
namespace {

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
  throw std::invalid_argument("unknown device '" + std::string(name) + "' (expected cpu or dml)");
}

const char* deviceName(Device device) { return device == Device::Cpu ? "cpu" : "dml"; }

OnnxModel::OnnxModel(const std::filesystem::path& path, Device device, const DimensionOverrides& fixed_dims)
    : device_(device) {
  if (!std::filesystem::exists(path)) throw std::runtime_error("model not found: " + path.string());

  Ort::SessionOptions options;
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  for (const auto& [name, value] : fixed_dims) options.AddFreeDimensionOverrideByName(name.c_str(), value);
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
  session_ = Ort::Session(environment(), path.c_str(), options);

  Ort::AllocatorWithDefaultOptions allocator;
  for (std::size_t i = 0; i < session_.GetInputCount(); ++i)
    input_names_.emplace_back(session_.GetInputNameAllocated(i, allocator).get());
  for (std::size_t i = 0; i < session_.GetOutputCount(); ++i)
    output_names_.emplace_back(session_.GetOutputNameAllocated(i, allocator).get());
  if (input_names_.size() != 1) throw std::runtime_error("expected a single-input model: " + path.string());
}

std::vector<Ort::Value> OnnxModel::run(std::vector<float>& input, const std::array<std::int64_t, 4>& shape) {
  Ort::Value tensor =
      Ort::Value::CreateTensor<float>(memory_info_, input.data(), input.size(), shape.data(), shape.size());
  const char* in_name = input_names_[0].c_str();
  std::vector<const char*> out_names;
  for (const auto& n : output_names_) out_names.push_back(n.c_str());
  return session_.Run(Ort::RunOptions{nullptr}, &in_name, &tensor, 1, out_names.data(), out_names.size());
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
