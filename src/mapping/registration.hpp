#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include <Eigen/Core>

#include "core/pose.hpp"
#include "mapping/point_cloud.hpp"

namespace neuroslam {

enum class IcpMethod { PointToPoint, PointToPlane };

struct IcpParams {
  IcpMethod method = IcpMethod::PointToPlane;
  int max_iterations = 30;
  double max_correspondence_m = 0.05;  // nearest-neighbour pairs farther apart are ignored
  double min_translation_m = 1e-5;     // converged once an update moves less than this
  double min_rotation_rad = 1e-5;      // ... and rotates less than this
};

struct IcpResult {
  Pose T_target_source = Pose::Identity();
  int iterations = 0;
  bool converged = false;           // the last update fell below both thresholds
  std::size_t correspondences = 0;  // pairs used in the last iteration
  double fitness = 0.0;             // correspondences / source points
  double rmse_m = 0.0;              // point-to-point distance over those pairs, before the last update
};

/// Point positions of a cloud.
std::vector<Eigen::Vector3f> cloudPoints(const PointCloud& cloud);

/// Unit normals by PCA: the eigenvector of the smallest eigenvalue of the
/// covariance of each point and its k - 1 nearest neighbours, flipped to face
/// `viewpoint`. Fewer than 3 points give zero normals.
std::vector<Eigen::Vector3f> estimateNormals(const std::vector<Eigen::Vector3f>& points, int k = 10,
                                             const Eigen::Vector3f& viewpoint = Eigen::Vector3f::Zero());

/// A target cloud prepared once for many alignments: its kd-tree and, for
/// point-to-plane ICP, its normals.
class IcpTarget {
 public:
  explicit IcpTarget(std::vector<Eigen::Vector3f> points, int normal_neighbors = 10,
                     const Eigen::Vector3f& viewpoint = Eigen::Vector3f::Zero());
  ~IcpTarget();
  IcpTarget(IcpTarget&&) noexcept;
  IcpTarget& operator=(IcpTarget&&) noexcept;

  /// Iterative closest point from `initial`. Each iteration pairs every
  /// source point (moved by the current estimate) with its nearest target
  /// point within max_correspondence_m, then updates the estimate:
  ///  - point-to-point: the closed-form rigid fit of the pairs (Umeyama, no scale);
  ///  - point-to-plane: one Gauss-Newton step of sum (n . (R p + t - q))^2,
  ///    linearized in the rotation, with the target normals n.
  /// Fewer than 6 pairs stop it unconverged.
  IcpResult align(const std::vector<Eigen::Vector3f>& source, const Pose& initial = Pose::Identity(),
                  const IcpParams& params = {}) const;

  const std::vector<Eigen::Vector3f>& points() const;
  const std::vector<Eigen::Vector3f>& normals() const { return normals_; }

 private:
  struct Index;  // owns the points, so the kd-tree's reference to them survives a move
  std::unique_ptr<Index> index_;
  std::vector<Eigen::Vector3f> normals_;
};

}  // namespace neuroslam
