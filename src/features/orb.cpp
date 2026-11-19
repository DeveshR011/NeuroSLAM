#include "features/orb.hpp"

namespace neuroslam {

OrbExtractor::OrbExtractor(int max_features) : orb_(cv::ORB::create(max_features)) {}

Features OrbExtractor::extract(const cv::Mat& gray) {
  Features features;
  orb_->detectAndCompute(gray, cv::noArray(), features.keypoints, features.descriptors);
  return features;
}

}  // namespace neuroslam
