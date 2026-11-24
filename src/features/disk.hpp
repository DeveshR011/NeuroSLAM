#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "features/features.hpp"
#include "inference/onnx_model.hpp"

namespace neuroslam {

/// DISK (learned keypoints + 128-d float descriptors from a colour image) via
/// ONNX Runtime. A drop-in alternative to SuperPoint: the same Features, matched
/// with the ratio test (L2 norm).
class DiskExtractor {
 public:
  /// The session is built for `image_size` so the input shape is static.
  DiskExtractor(const std::filesystem::path& model, Device device, cv::Size image_size, int max_features = 1000);

  /// `color` is an 8-bit BGR image. Keeps the `max_features` highest-scoring keypoints.
  Features extract(const cv::Mat& color);

  const InferenceTiming& lastTiming() const { return timing_; }
  std::string describe() const { return model_.describe(); }

 private:
  cv::Size image_size_;
  OnnxModel model_;
  int max_features_;
  std::vector<float> input_;  // reused [1,3,H,W] buffer, RGB in [0, 1]
  InferenceTiming timing_;
};

}  // namespace neuroslam
