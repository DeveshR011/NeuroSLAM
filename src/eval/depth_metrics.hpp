#pragma once

#include <cstddef>

#include <opencv2/core.hpp>

namespace neuroslam {

struct DepthMetrics {
  double abs_rel = 0.0;       // mean |d - d*| / d*
  double rmse_m = 0.0;        // sqrt(mean (d - d*)^2)
  double delta1 = 0.0;        // fraction with max(d/d*, d*/d) < 1.25
  double scale = 1.0;         // factor applied to the prediction (1 unless aligned)
  std::size_t pixels = 0;     // valid pixels compared
};

/// Compares a predicted depth map with reference depth (both CV_32F metres,
/// same size) over pixels whose reference lies in [min, max] and whose
/// prediction is positive. With `align_median` the prediction is first scaled
/// by median(reference) / median(prediction), the usual scale-invariant protocol.
DepthMetrics computeDepthMetrics(const cv::Mat& predicted, const cv::Mat& reference, bool align_median,
                                 double min_depth_m = 0.1, double max_depth_m = 10.0);

}  // namespace neuroslam
