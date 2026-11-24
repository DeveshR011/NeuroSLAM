#include "features/disk.hpp"

#include <stdexcept>

#include "core/latency.hpp"
#include "features/superpoint.hpp"

namespace neuroslam {

DiskExtractor::DiskExtractor(const std::filesystem::path& model, Device device, cv::Size image_size,
                             int max_features)
    : image_size_(image_size),
      model_(model, device, {{"height", image_size.height}, {"width", image_size.width}}),
      max_features_(max_features) {}

Features DiskExtractor::extract(const cv::Mat& color) {
  if (color.type() != CV_8UC3 || color.size() != image_size_) {
    throw std::invalid_argument("DISK expects an 8-bit BGR image of the size given at construction");
  }

  // Planar RGB in [0, 1].
  Stopwatch t;
  const int h = color.rows, w = color.cols;
  input_.resize(static_cast<std::size_t>(3 * h * w));
  std::vector<cv::Mat> planes{cv::Mat(h, w, CV_32F, input_.data() + 2 * h * w),  // B -> plane 2
                              cv::Mat(h, w, CV_32F, input_.data() + h * w),      // G -> plane 1
                              cv::Mat(h, w, CV_32F, input_.data())};             // R -> plane 0
  cv::Mat as_float;
  color.convertTo(as_float, CV_32FC3, 1.0 / 255.0);
  cv::split(as_float, planes);
  timing_.preprocess_ms = t.elapsedMs();

  t = Stopwatch();
  auto outputs = model_.run(input_, {1, 3, h, w});
  timing_.inference_ms = t.elapsedMs();

  t = Stopwatch();
  Features features = strongestKeypoints(outputs, max_features_, "DISK");
  timing_.postprocess_ms = t.elapsedMs();
  return features;
}

}  // namespace neuroslam
