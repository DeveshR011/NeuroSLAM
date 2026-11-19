#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "inference/onnx_model.hpp"

namespace neuroslam {

/// Network input size for an image: height = `input_height`, width keeps the
/// aspect ratio; both are multiples of 14 (the ViT patch size).
cv::Size depthNetworkInputSize(cv::Size image, int input_height);

/// Monocular depth network (Depth Anything V2) via ONNX Runtime. With the
/// metric "indoor" head the output is in metres; relative-depth exports need
/// scale alignment before use (see computeDepthMetrics). The session is built
/// for one image size so that every tensor shape is static.
class NeuralDepth {
 public:
  NeuralDepth(const std::filesystem::path& model, Device device, cv::Size image_size, int input_height = 392);

  /// Depth (CV_32F) at the image's resolution, from a BGR image of the size
  /// given at construction.
  cv::Mat predict(const cv::Mat& bgr);

  cv::Size inputSize() const { return input_size_; }
  const InferenceTiming& lastTiming() const { return timing_; }
  std::string describe() const { return model_.describe(); }

 private:
  cv::Size image_size_;
  cv::Size input_size_;
  OnnxModel model_;
  std::vector<float> input_;  // reused NCHW buffer
  InferenceTiming timing_;
};

}  // namespace neuroslam
