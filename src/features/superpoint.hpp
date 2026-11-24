#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "features/features.hpp"
#include "inference/onnx_model.hpp"

namespace neuroslam {

/// SuperPoint (learned keypoints + 256-d float descriptors) via ONNX Runtime.
/// Produces the same Features struct as ORB, so it is a drop-in replacement
/// for tracking; matchDescriptors switches to the L2 norm automatically.
class SuperPointExtractor {
 public:
  /// The session is built for `image_size` so the input shape is static.
  SuperPointExtractor(const std::filesystem::path& model, Device device, cv::Size image_size,
                      int max_features = 1000);

  /// Keeps the `max_features` highest-scoring keypoints.
  Features extract(const cv::Mat& gray);

  const InferenceTiming& lastTiming() const { return timing_; }
  std::string describe() const { return model_.describe(); }

 private:
  cv::Size image_size_;
  OnnxModel model_;
  int max_features_;
  std::vector<float> input_;  // reused [1,1,H,W] buffer
  InferenceTiming timing_;
};

/// Decodes a keypoint network's outputs: keypoints [1,N,2] (x, y; int64 or
/// float), scores [1,N] and descriptors [1,N,D]. Keeps the `max_features`
/// highest-scoring keypoints. Shared by SuperPoint and DISK.
Features strongestKeypoints(const std::vector<Ort::Value>& outputs, int max_features, const char* model_name);

}  // namespace neuroslam
