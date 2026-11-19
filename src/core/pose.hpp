#pragma once

#include <vector>

#include <Eigen/Geometry>

namespace neuroslam {

/// Rigid transform. Named T_a_b, it maps points from frame b into frame a:
/// p_a = T_a_b * p_b. T_world_cam is therefore the camera pose in the world.
using Pose = Eigen::Isometry3d;

struct StampedPose {
  double timestamp = 0.0;  // seconds
  Pose T_world_cam = Pose::Identity();
};

using Trajectory = std::vector<StampedPose>;

/// Rotation angle of a transform in radians, in [0, pi].
inline double rotationAngle(const Pose& T) {
  return Eigen::AngleAxisd(T.rotation()).angle();
}

}  // namespace neuroslam
