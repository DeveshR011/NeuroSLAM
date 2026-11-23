#include "mapping/registration.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <nanoflann.hpp>

namespace neuroslam {
namespace {

struct PointsAdaptor {
  const std::vector<Eigen::Vector3f>& points;
  std::size_t kdtree_get_point_count() const { return points.size(); }
  float kdtree_get_pt(std::size_t i, std::size_t dim) const { return points[i][static_cast<int>(dim)]; }
  template <class BBox>
  bool kdtree_get_bbox(BBox&) const {
    return false;
  }
};

using PointsTree =
    nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<float, PointsAdaptor>, PointsAdaptor, 3>;

/// Normals of `points` with an existing kd-tree over them.
std::vector<Eigen::Vector3f> normalsWithTree(const std::vector<Eigen::Vector3f>& points, const PointsTree& tree, int k,
                                             const Eigen::Vector3f& viewpoint) {
  std::vector<Eigen::Vector3f> normals(points.size(), Eigen::Vector3f::Zero());
  if (points.size() < 3) return normals;
  const std::size_t want = std::min<std::size_t>(std::max(k, 3), points.size());
  std::vector<std::uint32_t> indices(want);
  std::vector<float> sq_dists(want);
  for (std::size_t i = 0; i < points.size(); ++i) {
    const std::size_t found = tree.knnSearch(points[i].data(), want, indices.data(), sq_dists.data());
    if (found < 3) continue;
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (std::size_t j = 0; j < found; ++j) mean += points[indices[j]].cast<double>();
    mean /= static_cast<double>(found);
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (std::size_t j = 0; j < found; ++j) {
      const Eigen::Vector3d d = points[indices[j]].cast<double>() - mean;
      cov += d * d.transpose();
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);  // eigenvalues ascending
    Eigen::Vector3f n = solver.eigenvectors().col(0).cast<float>();
    if (n.dot(viewpoint - points[i]) < 0.f) n = -n;
    normals[i] = n;
  }
  return normals;
}

}  // namespace

struct IcpTarget::Index {
  explicit Index(std::vector<Eigen::Vector3f> p)
      : points(std::move(p)), adaptor{points}, tree(3, adaptor, nanoflann::KDTreeSingleIndexAdaptorParams(10)) {}
  std::vector<Eigen::Vector3f> points;
  PointsAdaptor adaptor;
  PointsTree tree;
};

std::vector<Eigen::Vector3f> cloudPoints(const PointCloud& cloud) {
  std::vector<Eigen::Vector3f> points;
  points.reserve(cloud.size());
  for (const ColoredPoint& p : cloud) points.emplace_back(p.x, p.y, p.z);
  return points;
}

std::vector<Eigen::Vector3f> estimateNormals(const std::vector<Eigen::Vector3f>& points, int k,
                                             const Eigen::Vector3f& viewpoint) {
  const PointsAdaptor adaptor{points};
  const PointsTree tree(3, adaptor, nanoflann::KDTreeSingleIndexAdaptorParams(10));
  return normalsWithTree(points, tree, k, viewpoint);
}

IcpTarget::IcpTarget(std::vector<Eigen::Vector3f> points, int normal_neighbors, const Eigen::Vector3f& viewpoint)
    : index_(std::make_unique<Index>(std::move(points))) {
  if (index_->points.empty()) throw std::invalid_argument("IcpTarget: empty target cloud");
  normals_ = normalsWithTree(index_->points, index_->tree, normal_neighbors, viewpoint);
}

IcpTarget::~IcpTarget() = default;
IcpTarget::IcpTarget(IcpTarget&&) noexcept = default;
IcpTarget& IcpTarget::operator=(IcpTarget&&) noexcept = default;

const std::vector<Eigen::Vector3f>& IcpTarget::points() const { return index_->points; }

IcpResult IcpTarget::align(const std::vector<Eigen::Vector3f>& source, const Pose& initial,
                           const IcpParams& params) const {
  IcpResult result;
  result.T_target_source = initial;
  if (source.empty()) return result;
  const float max_sq = static_cast<float>(params.max_correspondence_m * params.max_correspondence_m);
  const std::vector<Eigen::Vector3f>& target = index_->points;

  Eigen::Matrix3Xd src(3, source.size()), dst(3, source.size());
  std::vector<int> target_index(source.size());
  for (int iteration = 0; iteration < params.max_iterations; ++iteration) {
    const Eigen::Isometry3f T = result.T_target_source.cast<float>();
    std::size_t pairs = 0;
    double sq_sum = 0.0;
    for (std::size_t i = 0; i < source.size(); ++i) {
      const Eigen::Vector3f p = T * source[i];
      std::uint32_t nearest = 0;
      float sq_dist = 0.f;
      if (index_->tree.knnSearch(p.data(), 1, &nearest, &sq_dist) == 0 || sq_dist > max_sq) continue;
      if (params.method == IcpMethod::PointToPlane && normals_[nearest].isZero()) continue;
      src.col(static_cast<Eigen::Index>(pairs)) = p.cast<double>();
      dst.col(static_cast<Eigen::Index>(pairs)) = target[nearest].cast<double>();
      target_index[pairs] = static_cast<int>(nearest);
      sq_sum += sq_dist;
      ++pairs;
    }
    result.iterations = iteration + 1;
    result.correspondences = pairs;
    result.fitness = static_cast<double>(pairs) / static_cast<double>(source.size());
    result.rmse_m = pairs ? std::sqrt(sq_sum / static_cast<double>(pairs)) : 0.0;
    if (pairs < 6) return result;

    // Update in the target frame, applied on the left: T <- delta * T.
    Pose delta = Pose::Identity();
    if (params.method == IcpMethod::PointToPoint) {
      const auto n = static_cast<Eigen::Index>(pairs);
      delta.matrix() = Eigen::umeyama(src.leftCols(n), dst.leftCols(n), false);
    } else {
      // r_i = n . (p + w x p + t - q); unknowns x = [w; t].
      Eigen::Matrix<double, 6, 6> JtJ = Eigen::Matrix<double, 6, 6>::Zero();
      Eigen::Matrix<double, 6, 1> Jtr = Eigen::Matrix<double, 6, 1>::Zero();
      for (std::size_t i = 0; i < pairs; ++i) {
        const Eigen::Vector3d p = src.col(static_cast<Eigen::Index>(i));
        const Eigen::Vector3d q = dst.col(static_cast<Eigen::Index>(i));
        const Eigen::Vector3d n = normals_[target_index[i]].cast<double>();
        Eigen::Matrix<double, 6, 1> J;
        J << p.cross(n), n;
        const double r = n.dot(p - q);
        JtJ += J * J.transpose();
        Jtr += J * r;
      }
      const Eigen::Matrix<double, 6, 1> x = JtJ.ldlt().solve(-Jtr);
      if (!x.allFinite()) return result;
      const Eigen::Vector3d w = x.head<3>();
      const double angle = w.norm();
      if (angle > 0.0) delta.linear() = Eigen::AngleAxisd(angle, w / angle).toRotationMatrix();
      delta.translation() = x.tail<3>();
    }
    result.T_target_source = delta * result.T_target_source;
    if (delta.translation().norm() < params.min_translation_m && rotationAngle(delta) < params.min_rotation_rad) {
      result.converged = true;
      return result;
    }
  }
  return result;
}

}  // namespace neuroslam
