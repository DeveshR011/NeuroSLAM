#include "backend/bundle_adjustment.hpp"

#include <array>
#include <stdexcept>

#include <ceres/ceres.h>

namespace neuroslam {
namespace {

/// Residual of one observation. Parameters: q_cam_world (x, y, z, w),
/// t_cam_world, p_world. kDepth adds the disparity residual.
template <bool kDepth>
struct ObservationError {
  CameraIntrinsics cam;
  Eigen::Vector2d pixel;
  double inverse_depth;  // 1 / measured depth, kDepth only
  double baseline_fx;

  template <typename T>
  bool operator()(const T* q_ptr, const T* t_ptr, const T* p_ptr, T* residual) const {
    const Eigen::Map<const Eigen::Quaternion<T>> q_cw(q_ptr);
    const Eigen::Map<const Eigen::Matrix<T, 3, 1>> t_cw(t_ptr), p_w(p_ptr);
    const Eigen::Matrix<T, 3, 1> p_c = q_cw * p_w + t_cw;
    const T inv_z = T(1.0) / p_c.z();
    const T x = p_c.x() * inv_z;
    const T y = p_c.y() * inv_z;

    // OpenCV distortion: k1, k2, p1, p2, k3.
    const T r2 = x * x + y * y;
    const T radial = T(1.0) + r2 * (T(cam.dist[0]) + r2 * (T(cam.dist[1]) + r2 * T(cam.dist[4])));
    const T xd = x * radial + T(2.0 * cam.dist[2]) * x * y + T(cam.dist[3]) * (r2 + T(2.0) * x * x);
    const T yd = y * radial + T(cam.dist[2]) * (r2 + T(2.0) * y * y) + T(2.0 * cam.dist[3]) * x * y;

    residual[0] = T(cam.fx) * xd + T(cam.cx) - T(pixel.x());
    residual[1] = T(cam.fy) * yd + T(cam.cy) - T(pixel.y());
    if constexpr (kDepth) residual[2] = T(baseline_fx) * (inv_z - T(inverse_depth));
    return true;
  }
};

}  // namespace

BaSummary bundleAdjust(std::vector<Pose>& T_world_cams, const std::vector<bool>& fixed,
                       std::vector<Eigen::Vector3d>& landmarks, const std::vector<BaObservation>& observations,
                       const CameraIntrinsics& camera, const BaParams& params) {
  const int n_cams = static_cast<int>(T_world_cams.size());
  if (fixed.size() != T_world_cams.size()) throw std::invalid_argument("bundleAdjust: fixed size mismatch");

  // Optimize T_cam_world, which makes the projection a single transform.
  std::vector<std::array<double, 4>> q(static_cast<std::size_t>(n_cams));
  std::vector<std::array<double, 3>> t(static_cast<std::size_t>(n_cams));
  for (int i = 0; i < n_cams; ++i) {
    const Pose T_cw = T_world_cams[i].inverse();
    const Eigen::Quaterniond qi(T_cw.rotation());
    q[i] = {qi.x(), qi.y(), qi.z(), qi.w()};
    t[i] = {T_cw.translation().x(), T_cw.translation().y(), T_cw.translation().z()};
  }

  ceres::EigenQuaternionManifold quaternion_manifold;  // must outlive the problem
  ceres::Problem::Options problem_options;
  problem_options.manifold_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
  ceres::Problem problem(problem_options);

  for (const BaObservation& o : observations) {
    if (o.camera < 0 || o.camera >= n_cams || o.landmark < 0 || o.landmark >= static_cast<int>(landmarks.size())) {
      throw std::invalid_argument("bundleAdjust: observation index out of range");
    }
    double* q_ptr = q[o.camera].data();
    double* t_ptr = t[o.camera].data();
    double* p_ptr = landmarks[o.landmark].data();
    if (o.depth_m > 0.0) {
      auto* cost = new ceres::AutoDiffCostFunction<ObservationError<true>, 3, 4, 3, 3>(
          new ObservationError<true>{camera, o.pixel, 1.0 / o.depth_m, params.baseline_fx});
      problem.AddResidualBlock(cost, new ceres::HuberLoss(params.huber_depth), q_ptr, t_ptr, p_ptr);
    } else {
      auto* cost = new ceres::AutoDiffCostFunction<ObservationError<false>, 2, 4, 3, 3>(
          new ObservationError<false>{camera, o.pixel, 0.0, params.baseline_fx});
      problem.AddResidualBlock(cost, new ceres::HuberLoss(params.huber_mono), q_ptr, t_ptr, p_ptr);
    }
  }
  for (int i = 0; i < n_cams; ++i) {
    if (!problem.HasParameterBlock(q[i].data())) continue;
    problem.SetManifold(q[i].data(), &quaternion_manifold);
    if (fixed[i]) {
      problem.SetParameterBlockConstant(q[i].data());
      problem.SetParameterBlockConstant(t[i].data());
    }
  }

  ceres::Solver::Options options;
  options.linear_solver_type = ceres::DENSE_SCHUR;  // few cameras, many landmarks
  options.max_num_iterations = params.max_iterations;
  options.logging_type = ceres::SILENT;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);

  for (int i = 0; i < n_cams; ++i) {
    Pose T_cw = Pose::Identity();
    T_cw.linear() = Eigen::Quaterniond(q[i][3], q[i][0], q[i][1], q[i][2]).normalized().toRotationMatrix();
    T_cw.translation() = Eigen::Vector3d(t[i][0], t[i][1], t[i][2]);
    T_world_cams[i] = T_cw.inverse();
  }
  return {static_cast<int>(summary.iterations.size()), summary.initial_cost, summary.final_cost};
}

}  // namespace neuroslam
