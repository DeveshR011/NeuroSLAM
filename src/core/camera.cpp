#include "core/camera.hpp"

#include <stdexcept>

#include <opencv2/calib3d.hpp>

namespace neuroslam {

std::vector<Eigen::Vector3d> backProject(const CameraIntrinsics& cam,
                                         const std::vector<cv::Point2f>& pixels,
                                         const std::vector<double>& depths) {
  if (pixels.size() != depths.size()) {
    throw std::invalid_argument("backProject: pixels and depths differ in size");
  }
  std::vector<Eigen::Vector3d> points;
  if (pixels.empty()) return points;

  // OpenCV's default of 5 fixed iterations is not enough for strong radial
  // distortion such as TUM freiburg1 (k3 = 1.16), so iterate to convergence.
  std::vector<cv::Point2f> normalized;
  cv::undistortPoints(pixels, normalized, cam.K(), cam.dist, cv::noArray(), cv::noArray(),
                      cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 50, 1e-10));

  points.reserve(pixels.size());
  for (std::size_t i = 0; i < pixels.size(); ++i) {
    const double z = depths[i];
    points.emplace_back(normalized[i].x * z, normalized[i].y * z, z);
  }
  return points;
}

}  // namespace neuroslam
