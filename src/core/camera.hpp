#pragma once

#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

namespace neuroslam {

/// Pinhole intrinsics plus OpenCV's 5-parameter distortion (k1, k2, p1, p2, k3).
struct CameraIntrinsics {
  double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
  cv::Vec<double, 5> dist{};  // all zeros = no distortion

  cv::Matx33d K() const { return {fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0}; }
};

/// Back-projects raw (distorted) pixel coordinates with metric depth Z into 3D
/// points in the camera frame: X = x_n * Z, Y = y_n * Z, where (x_n, y_n) are the
/// undistorted normalized coordinates. `pixels` and `depths` must have equal size.
std::vector<Eigen::Vector3d> backProject(const CameraIntrinsics& cam,
                                         const std::vector<cv::Point2f>& pixels,
                                         const std::vector<double>& depths);

}  // namespace neuroslam
