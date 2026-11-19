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

}  // namespace neuroslam
