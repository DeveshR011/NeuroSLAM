#include "eval/depth_metrics.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace neuroslam {
namespace {

double median(std::vector<double> v) {
  const auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
  std::nth_element(v.begin(), mid, v.end());
  return *mid;
}

}  // namespace

DepthMetrics computeDepthMetrics(const cv::Mat& predicted, const cv::Mat& reference, bool align_median,
                                 double min_depth_m, double max_depth_m) {
  if (predicted.size() != reference.size() || predicted.type() != CV_32F || reference.type() != CV_32F) {
    throw std::invalid_argument("computeDepthMetrics: expected two CV_32F maps of equal size");
  }
  std::vector<double> pred, ref;
  for (int v = 0; v < reference.rows; ++v) {
    const float* p = predicted.ptr<float>(v);
    const float* r = reference.ptr<float>(v);
    for (int u = 0; u < reference.cols; ++u) {
      if (r[u] < min_depth_m || r[u] > max_depth_m || !(p[u] > 0.f)) continue;
      pred.push_back(p[u]);
      ref.push_back(r[u]);
    }
  }

  DepthMetrics m;
  m.pixels = ref.size();
  if (m.pixels == 0) return m;
  if (align_median) m.scale = median(ref) / median(pred);

  double abs_rel = 0.0, sq = 0.0, within = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double d = pred[i] * m.scale;
    abs_rel += std::abs(d - ref[i]) / ref[i];
    sq += (d - ref[i]) * (d - ref[i]);
    within += std::max(d / ref[i], ref[i] / d) < 1.25 ? 1.0 : 0.0;
  }
  const double n = static_cast<double>(ref.size());
  m.abs_rel = abs_rel / n;
  m.rmse_m = std::sqrt(sq / n);
  m.delta1 = within / n;
  return m;
}


cv::Mat alignInverseDepth(const cv::Mat& inverse, const cv::Mat& reference, InverseDepthFit* fit, double min_depth_m,
                          double max_depth_m) {
  if (inverse.size() != reference.size() || inverse.type() != CV_32F || reference.type() != CV_32F) {
    throw std::invalid_argument("alignInverseDepth: expected two CV_32F maps of equal size");
  }
  // Normal equations of min sum (s * x + t - y)^2, y = 1 / reference.
  double sxx = 0.0, sx = 0.0, sxy = 0.0, sy = 0.0, n = 0.0;
  for (int v = 0; v < reference.rows; ++v) {
    const float* x = inverse.ptr<float>(v);
    const float* r = reference.ptr<float>(v);
    for (int u = 0; u < reference.cols; ++u) {
      if (r[u] < min_depth_m || r[u] > max_depth_m || !std::isfinite(x[u])) continue;
      const double y = 1.0 / r[u];
      sxx += double(x[u]) * x[u];
      sx += x[u];
      sxy += x[u] * y;
      sy += y;
      n += 1.0;
    }
  }
  InverseDepthFit f;
  f.pixels = static_cast<std::size_t>(n);
  const double det = n * sxx - sx * sx;
  if (n >= 2.0 && std::abs(det) > 0.0) {
    f.scale = (n * sxy - sx * sy) / det;
    f.shift = (sy - f.scale * sx) / n;
  }
  if (fit) *fit = f;

  cv::Mat depth(inverse.size(), CV_32F);
  for (int v = 0; v < inverse.rows; ++v) {
    const float* x = inverse.ptr<float>(v);
    float* d = depth.ptr<float>(v);
    for (int u = 0; u < inverse.cols; ++u) {
      const double y = f.scale * x[u] + f.shift;
      d[u] = y > 0.0 ? static_cast<float>(std::clamp(1.0 / y, min_depth_m, max_depth_m)) : 0.f;
    }
  }
  return depth;
}

cv::Mat inverseDepth(const cv::Mat& depth) {
  if (depth.type() != CV_32F) throw std::invalid_argument("inverseDepth: expected CV_32F");
  cv::Mat inverse(depth.size(), CV_32F);
  for (int v = 0; v < depth.rows; ++v) {
    const float* d = depth.ptr<float>(v);
    float* x = inverse.ptr<float>(v);
    for (int u = 0; u < depth.cols; ++u) x[u] = d[u] > 0.f ? 1.f / d[u] : 0.f;
  }
  return inverse;
}

}  // namespace neuroslam
