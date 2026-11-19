#pragma once

#include <vector>

#include <opencv2/core.hpp>

namespace neuroslam {

/// Keypoints and their descriptors (row i describes keypoints[i]).
/// Binary descriptors (ORB) are CV_8U; float descriptors (SuperPoint) are CV_32F.
struct Features {
  std::vector<cv::KeyPoint> keypoints;
  cv::Mat descriptors;
};

/// Brute-force matching with Lowe's ratio test: keep a match only if its
/// distance is below `ratio` times the second-best distance. The norm follows
/// the descriptor type: Hamming for CV_8U, L2 for CV_32F.
std::vector<cv::DMatch> matchDescriptors(const cv::Mat& query, const cv::Mat& train, float ratio = 0.8f);

}  // namespace neuroslam
