#pragma once

#include <opencv2/features2d.hpp>

#include "features/features.hpp"

namespace neuroslam {

/// ORB (FAST keypoints + rotated BRIEF, 256-bit descriptors) over an 8-level pyramid.
class OrbExtractor {
 public:
  explicit OrbExtractor(int max_features = 1000);
  Features extract(const cv::Mat& gray);

 private:
  cv::Ptr<cv::ORB> orb_;
};

}  // namespace neuroslam
