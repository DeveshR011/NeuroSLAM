#pragma once

#include <cstdint>

#include <opencv2/core.hpp>

namespace neuroslam {

/// One time-aligned RGB-D observation.
struct RgbdFrame {
  std::uint64_t id = 0;
  double timestamp = 0.0;  // seconds
  cv::Mat color;           // CV_8UC3, BGR
  cv::Mat gray;            // CV_8UC1
  cv::Mat depth;           // CV_32FC1, metres, 0 = invalid
};

/// Depth (metres) at the pixel nearest to `pt`, or 0 if outside the image.
inline double depthAt(const cv::Mat& depth_m, const cv::Point2f& pt) {
  const int u = cvRound(pt.x);
  const int v = cvRound(pt.y);
  if (u < 0 || v < 0 || u >= depth_m.cols || v >= depth_m.rows) return 0.0;
  return depth_m.at<float>(v, u);
}

}  // namespace neuroslam
