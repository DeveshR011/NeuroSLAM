#include "features/features.hpp"

#include <stdexcept>

#include <opencv2/features2d.hpp>

namespace neuroslam {

std::vector<cv::DMatch> matchDescriptors(const cv::Mat& query, const cv::Mat& train, float ratio) {
  if (query.empty() || train.empty()) return {};
  if (query.type() != train.type()) throw std::invalid_argument("matchDescriptors: descriptor types differ");

  const int norm = query.depth() == CV_8U ? cv::NORM_HAMMING : cv::NORM_L2;
  cv::BFMatcher matcher(norm);
  std::vector<std::vector<cv::DMatch>> knn;
  matcher.knnMatch(query, train, knn, 2);

  std::vector<cv::DMatch> matches;
  for (const auto& candidates : knn) {
    if (candidates.size() == 2 && candidates[0].distance < ratio * candidates[1].distance) {
      matches.push_back(candidates[0]);
    }
  }
  return matches;
}

}  // namespace neuroslam
