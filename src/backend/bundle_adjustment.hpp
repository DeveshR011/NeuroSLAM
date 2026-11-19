#pragma once

#include <vector>

#include <Eigen/Core>

#include "core/camera.hpp"
#include "core/pose.hpp"

namespace neuroslam {

/// Landmark `landmark` seen by camera `camera` at raw (distorted) `pixel`.
/// `depth_m` > 0 adds an RGB-D depth residual for this observation.
struct BaObservation {
  int camera = 0;
  int landmark = 0;
  Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
  double depth_m = 0.0;
};

struct BaParams {
  // Depth enters as a virtual-stereo disparity residual, bf * (1/z_est - 1/z_meas),
  // in pixels (as in ORB-SLAM2 for RGB-D). bf = 40 px*m is ORB-SLAM2's TUM
  // setting; it makes a 1 px disparity error worth z^2/40 of depth error.
  double baseline_fx = 40.0;
  // Huber thresholds on the whitened residual (sigma = 1 px): chi-square 95%
  // for 2 and 3 degrees of freedom.
  double huber_mono = 2.448;   // sqrt(5.991)
  double huber_depth = 2.796;  // sqrt(7.815)
  int max_iterations = 10;
};

struct BaSummary {
  int iterations = 0;
  double initial_cost = 0.0;
  double final_cost = 0.0;
};

/// Bundle adjustment of camera poses (T_world_cam) and world landmarks by
/// reprojection error with the full OpenCV distortion model, plus a depth
/// term where depth was measured. Cameras with `fixed[i]` stay constant.
BaSummary bundleAdjust(std::vector<Pose>& T_world_cams, const std::vector<bool>& fixed,
                       std::vector<Eigen::Vector3d>& landmarks, const std::vector<BaObservation>& observations,
                       const CameraIntrinsics& camera, const BaParams& params = {});

}  // namespace neuroslam
