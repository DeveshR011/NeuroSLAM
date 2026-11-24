#pragma once

#include <optional>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "core/camera.hpp"
#include "core/pose.hpp"

namespace neuroslam {

struct PnpParams {
  int iterations = 200;
  float reprojection_error_px = 3.0f;
  double confidence = 0.999;
  int min_inliers = 20;
};

struct PnpResult {
  Pose T_cur_ref;            // maps points from the reference camera into the current camera
  std::vector<int> inliers;  // indices into the input correspondences
};

/// Robust 3D-2D pose: `points_ref` are 3D points in the reference camera frame,
/// `pixels_cur` their raw (distorted) observations in the current image.
/// Returns nullopt if RANSAC fails or fewer than `min_inliers` agree, before
/// or after OpenCV's final refinement (inliers behind the camera disagree).
std::optional<PnpResult> estimatePosePnp(const std::vector<Eigen::Vector3d>& points_ref,
                                         const std::vector<cv::Point2f>& pixels_cur,
                                         const CameraIntrinsics& cam, const PnpParams& params = {});

/// How many of `inliers` lie in front of the camera under `T_cur_ref` and
/// reproject within `max_error_px` of their observations. estimatePosePnp
/// keeps a refined pose only if this reaches `min_inliers` (with 3x the
/// RANSAC threshold).
int countConsistentInliers(const std::vector<Eigen::Vector3d>& points_ref, const std::vector<cv::Point2f>& pixels_cur,
                           const std::vector<int>& inliers, const Pose& T_cur_ref, const CameraIntrinsics& cam,
                           double max_error_px);

}  // namespace neuroslam
