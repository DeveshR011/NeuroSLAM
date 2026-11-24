#include "features/superpoint.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>

#include "core/latency.hpp"

namespace neuroslam {
namespace {

std::size_t elementCount(const Ort::Value& v) { return v.GetTensorTypeAndShapeInfo().GetElementCount(); }

}  // namespace

SuperPointExtractor::SuperPointExtractor(const std::filesystem::path& model, Device device, cv::Size image_size,
                                         int max_features)
    : image_size_(image_size),
      model_(model, device, {{"height", image_size.height}, {"width", image_size.width}}),
      max_features_(max_features) {}

Features SuperPointExtractor::extract(const cv::Mat& gray) {
  if (gray.type() != CV_8UC1 || gray.size() != image_size_) {
    throw std::invalid_argument("SuperPoint expects an 8-bit grayscale image of the size given at construction");
  }

  Stopwatch t;
  input_.resize(static_cast<std::size_t>(gray.total()));
  cv::Mat as_float(gray.size(), CV_32F, input_.data());
  gray.convertTo(as_float, CV_32F, 1.0 / 255.0);
  timing_.preprocess_ms = t.elapsedMs();

  t = Stopwatch();
  auto outputs = model_.run(input_, {1, 1, gray.rows, gray.cols});
  timing_.inference_ms = t.elapsedMs();

  t = Stopwatch();
  Features features = strongestKeypoints(outputs, max_features_, "SuperPoint");
  timing_.postprocess_ms = t.elapsedMs();
  return features;
}

Features strongestKeypoints(const std::vector<Ort::Value>& outputs, int max_features, const char* model_name) {
  if (outputs.size() < 3) {
    throw std::runtime_error(std::string(model_name) + " model must output keypoints, scores, descriptors");
  }
  const Ort::Value& kp_out = outputs[0];
  const Ort::Value& score_out = outputs[1];
  const Ort::Value& desc_out = outputs[2];
  const std::size_t n = elementCount(score_out);
  if (elementCount(kp_out) != 2 * n) {
    throw std::runtime_error(std::string(model_name) + " output sizes are inconsistent");
  }
  // The last axis is the descriptor size, even when there are no keypoints.
  const int dim = static_cast<int>(desc_out.GetTensorTypeAndShapeInfo().GetShape().back());
  if (dim < 1 || elementCount(desc_out) != n * static_cast<std::size_t>(dim)) {
    throw std::runtime_error(std::string(model_name) + " descriptors are not [1, N, D]");
  }
  const bool int_keypoints =
      kp_out.GetTensorTypeAndShapeInfo().GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  const float* scores = score_out.GetTensorData<float>();
  const float* descriptors = desc_out.GetTensorData<float>();
  auto keypointAt = [&](std::size_t i) -> cv::Point2f {
    if (int_keypoints) {
      const auto* kp = kp_out.GetTensorData<std::int64_t>();
      return {static_cast<float>(kp[2 * i]), static_cast<float>(kp[2 * i + 1])};
    }
    const auto* kp = kp_out.GetTensorData<float>();
    return {kp[2 * i], kp[2 * i + 1]};
  };

  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), std::size_t{0});
  const std::size_t keep = std::min(n, static_cast<std::size_t>(max_features));
  std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep), order.end(),
                    [&](std::size_t a, std::size_t b) { return scores[a] > scores[b]; });

  Features features;
  features.descriptors.create(static_cast<int>(keep), dim, CV_32F);
  features.keypoints.reserve(keep);
  for (std::size_t r = 0; r < keep; ++r) {
    const std::size_t i = order[r];
    features.keypoints.emplace_back(keypointAt(i), 8.0f, -1.0f, scores[i]);
    std::copy_n(descriptors + i * dim, dim, features.descriptors.ptr<float>(static_cast<int>(r)));
  }
  return features;
}

}  // namespace neuroslam
