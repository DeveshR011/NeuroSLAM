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

/// Least-squares scale and shift of an inverse-depth prediction against the
/// reference's inverse depth, the evaluation protocol for affine-invariant
/// models such as MiDaS.
struct InverseDepthFit {
  double scale = 1.0;
  double shift = 0.0;
  std::size_t pixels = 0;
};

/// Fits scale * inverse + shift to 1 / reference over the pixels whose
/// reference lies in [min, max], and returns the aligned depth in metres,
/// clamped to [min, max] (0 where the aligned inverse depth is not positive).
cv::Mat alignInverseDepth(const cv::Mat& inverse, const cv::Mat& reference, InverseDepthFit* fit = nullptr,
                          double min_depth_m = 0.1, double max_depth_m = 10.0);

/// 1 / depth where depth > 0, else 0 (to align a metric model the same way).
cv::Mat inverseDepth(const cv::Mat& depth);

}  // namespace neuroslam
