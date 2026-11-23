#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include <opencv2/core.hpp>

#include "inference/onnx_model.hpp"

namespace neuroslam {

/// What a depth network's output means.
enum class DepthOutput {
  MetricDepth,           // metres (Depth Anything V2 with the metric indoor head)
  RelativeInverseDepth,  // affine-invariant inverse depth (MiDaS): unknown scale and shift
};

/// A depth network the apps can load by name (the files fetch_deps.ps1 and
/// convert_models.py put under models/).
struct DepthModelSpec {
  std::string name;  // command-line name, e.g. "da2-s"
  std::string file;  // under the models directory
  DepthOutput output = DepthOutput::MetricDepth;
  cv::Size fixed_input;  // empty: dynamic ViT input (height = input_height, multiples of 14)
};

/// da2-s (default; Depth Anything V2-S metric indoor), da2-s-fp16, da2-s-int8,
/// da2-b (V2-B metric indoor) and midas-s (MiDaS v2.1 small, relative).
const std::vector<DepthModelSpec>& depthModels();

/// The spec named `name`. Throws std::invalid_argument for an unknown name.
const DepthModelSpec& depthModel(std::string_view name);

/// Network input size for an image: height = `input_height`, width keeps the
/// aspect ratio; both are multiples of 14 (the ViT patch size).
cv::Size depthNetworkInputSize(cv::Size image, int input_height);

/// Monocular depth network via ONNX Runtime. Metric models (Depth Anything V2
/// with the indoor head) return metres. Relative models (MiDaS) return
/// inverse depth with an unknown scale and shift, which needs alignment
/// before use (alignInverseDepth). The session is built for one image size so
/// that every tensor shape is static.
class NeuralDepth {
 public:
  /// A Depth Anything V2 metric model file (dynamic input).
  NeuralDepth(const std::filesystem::path& model, Device device, cv::Size image_size, int input_height = 392);

  /// The model `spec` from `models_dir`.
  NeuralDepth(const std::filesystem::path& models_dir, const DepthModelSpec& spec, Device device,
              cv::Size image_size, int input_height = 392);

  /// The network's output (CV_32F) at the image's resolution, from a BGR
  /// image of the size given at construction: depth in metres for a metric
  /// model, relative inverse depth otherwise (see output()).
  cv::Mat predict(const cv::Mat& bgr);

  DepthOutput output() const { return output_; }
  cv::Size inputSize() const { return input_size_; }
  const InferenceTiming& lastTiming() const { return timing_; }
  std::string describe() const { return model_.describe(); }

 private:
  NeuralDepth(const std::filesystem::path& model, DepthOutput output, cv::Size fixed_input, Device device,
              cv::Size image_size, int input_height);

  cv::Size image_size_;
  cv::Size input_size_;
  DepthOutput output_;
  OnnxModel model_;
  std::vector<float> input_;  // reused NCHW buffer
  InferenceTiming timing_;
};

}  // namespace neuroslam
