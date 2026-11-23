#include "depth/neural_depth.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "core/latency.hpp"

namespace neuroslam {
namespace {

constexpr int kPatch = 14;
const cv::Scalar kMean(0.485, 0.456, 0.406);  // ImageNet, RGB order (both model families)
const cv::Scalar kStd(0.229, 0.224, 0.225);

}  // namespace

const std::vector<DepthModelSpec>& depthModels() {
  static const std::vector<DepthModelSpec> models{
      {"da2-s", "depth_anything_v2_vits_indoor_dynamic.onnx", DepthOutput::MetricDepth, {}},
      {"da2-s-fp16", "depth_anything_v2_vits_indoor_dynamic_fp16.onnx", DepthOutput::MetricDepth, {}},
      {"da2-s-int8", "depth_anything_v2_vits_indoor_dynamic_int8.onnx", DepthOutput::MetricDepth, {}},
      {"da2-b", "depth_anything_v2_vitb_indoor_dynamic.onnx", DepthOutput::MetricDepth, {}},
      // MiDaS v2.1 small: the ONNX release is fixed at 256x256 and the image is
      // resized to it without keeping the aspect ratio, as in MiDaS's run_onnx.py.
      {"midas-s", "midas_v21_small.onnx", DepthOutput::RelativeInverseDepth, {256, 256}},
  };
  return models;
}

const DepthModelSpec& depthModel(std::string_view name) {
  for (const DepthModelSpec& spec : depthModels())
    if (spec.name == name) return spec;
  std::string known;
  for (const DepthModelSpec& spec : depthModels()) known += (known.empty() ? "" : ", ") + spec.name;
  throw std::invalid_argument("unknown depth model '" + std::string(name) + "' (" + known + ")");
}

cv::Size depthNetworkInputSize(cv::Size image, int input_height) {
  if (input_height % kPatch != 0) throw std::invalid_argument("depth input height must be a multiple of 14");
  const double width = static_cast<double>(image.width) * input_height / image.height;
  const int w = std::max(kPatch, static_cast<int>(std::lround(width / kPatch)) * kPatch);
  return {w, input_height};
}

NeuralDepth::NeuralDepth(const std::filesystem::path& model, Device device, cv::Size image_size, int input_height)
    : NeuralDepth(model, DepthOutput::MetricDepth, {}, device, image_size, input_height) {}

NeuralDepth::NeuralDepth(const std::filesystem::path& models_dir, const DepthModelSpec& spec, Device device,
                         cv::Size image_size, int input_height)
    : NeuralDepth(models_dir / spec.file, spec.output, spec.fixed_input, device, image_size, input_height) {}

NeuralDepth::NeuralDepth(const std::filesystem::path& model, DepthOutput output, cv::Size fixed_input,
                         Device device, cv::Size image_size, int input_height)
    : image_size_(image_size),
      input_size_(fixed_input.empty() ? depthNetworkInputSize(image_size, input_height) : fixed_input),
      output_(output),
      model_(model, device,
             fixed_input.empty()
                 ? OnnxModel::DimensionOverrides{{"batch_size", 1},
                                                 {"height", input_size_.height},
                                                 {"width", input_size_.width}}
                 : OnnxModel::DimensionOverrides{}) {}

cv::Mat NeuralDepth::predict(const cv::Mat& bgr) {
  if (bgr.size() != image_size_ || bgr.type() != CV_8UC3) {
    throw std::invalid_argument("NeuralDepth: expected a BGR image of the size given at construction");
  }
  Stopwatch t;
  const cv::Size size = input_size_;
  cv::Mat resized, rgb;
  cv::resize(bgr, resized, size, 0, 0, cv::INTER_CUBIC);
  cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
  rgb.convertTo(rgb, CV_32FC3, 1.0 / 255.0);
  cv::subtract(rgb, kMean, rgb);
  cv::divide(rgb, kStd, rgb);

  // HWC -> CHW straight into the reused input buffer.
  const std::size_t plane = static_cast<std::size_t>(size.area());
  input_.resize(3 * plane);
  cv::Mat channels[3];
  for (int c = 0; c < 3; ++c) channels[c] = cv::Mat(size, CV_32F, input_.data() + c * plane);
  cv::split(rgb, channels);
  timing_.preprocess_ms = t.elapsedMs();

  t = Stopwatch();
  auto outputs = model_.run(input_, {1, 3, size.height, size.width});
  timing_.inference_ms = t.elapsedMs();

  t = Stopwatch();
  const auto shape = outputs.at(0).GetTensorTypeAndShapeInfo().GetShape();  // [1,H,W] or [1,1,H,W]
  if (shape.size() < 2) throw std::runtime_error("unexpected depth output rank");
  const int out_h = static_cast<int>(shape[shape.size() - 2]);
  const int out_w = static_cast<int>(shape[shape.size() - 1]);
  const cv::Mat raw(out_h, out_w, CV_32F, outputs[0].GetTensorMutableData<float>());
  cv::Mat depth;
  cv::resize(raw, depth, bgr.size(), 0, 0, cv::INTER_LINEAR);  // copies out of the ORT buffer
  timing_.postprocess_ms = t.elapsedMs();
  return depth;
}

}  // namespace neuroslam
