#include "backend/pose_graph.hpp"

#include <array>
#include <stdexcept>

#include <ceres/ceres.h>

namespace neuroslam {
namespace {

struct RelativePoseError {
  Eigen::Quaterniond q_ab;
  Eigen::Vector3d t_ab;
  Eigen::Matrix<double, 6, 1> sqrt_information;  // diagonal

  template <typename T>
  bool operator()(const T* q_a_ptr, const T* t_a_ptr, const T* q_b_ptr, const T* t_b_ptr, T* residual_ptr) const {
    const Eigen::Map<const Eigen::Quaternion<T>> q_a(q_a_ptr), q_b(q_b_ptr);
    const Eigen::Map<const Eigen::Matrix<T, 3, 1>> t_a(t_a_ptr), t_b(t_b_ptr);
    // T_a_b = T_world_a^-1 * T_world_b
    const Eigen::Quaternion<T> q_a_inv = q_a.conjugate();
    const Eigen::Quaternion<T> q_ab_est = q_a_inv * q_b;
    const Eigen::Matrix<T, 3, 1> t_ab_est = q_a_inv * (t_b - t_a);
    const Eigen::Quaternion<T> delta = q_ab.template cast<T>().conjugate() * q_ab_est;

    Eigen::Map<Eigen::Matrix<T, 6, 1>> residual(residual_ptr);
    residual.template head<3>() = t_ab_est - t_ab.template cast<T>();
    residual.template tail<3>() = T(2.0) * delta.vec();
    for (int i = 0; i < 6; ++i) residual[i] *= T(sqrt_information[i]);
    return true;
  }
};

}  // namespace

PoseGraphSummary optimizePoseGraph(std::vector<Pose>& T_world_nodes, const std::vector<PoseGraphEdge>& edges,
                                   int fixed_node, const PoseGraphParams& params) {
  const int n = static_cast<int>(T_world_nodes.size());
  if (fixed_node < 0 || fixed_node >= n) throw std::invalid_argument("optimizePoseGraph: bad fixed node");

  // Parameter blocks: quaternion (x, y, z, w; Eigen's memory order) and translation.
  std::vector<std::array<double, 4>> q(static_cast<std::size_t>(n));
  std::vector<std::array<double, 3>> t(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const Eigen::Quaterniond qi(T_world_nodes[i].rotation());
    q[i] = {qi.x(), qi.y(), qi.z(), qi.w()};
    const Eigen::Vector3d ti = T_world_nodes[i].translation();
    t[i] = {ti.x(), ti.y(), ti.z()};
  }

  Eigen::Matrix<double, 6, 1> sqrt_information;
  sqrt_information << Eigen::Vector3d::Constant(1.0 / params.sigma_translation_m),
      Eigen::Vector3d::Constant(1.0 / params.sigma_rotation_rad);

  ceres::EigenQuaternionManifold quaternion_manifold;  // must outlive the problem
  ceres::Problem::Options problem_options;
  problem_options.manifold_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
  ceres::Problem problem(problem_options);
  for (const PoseGraphEdge& e : edges) {
    if (e.from < 0 || e.from >= n || e.to < 0 || e.to >= n) throw std::invalid_argument("optimizePoseGraph: bad edge");
    auto* cost = new ceres::AutoDiffCostFunction<RelativePoseError, 6, 4, 3, 4, 3>(
        new RelativePoseError{Eigen::Quaterniond(e.T_from_to.rotation()), e.T_from_to.translation(), sqrt_information});
    ceres::LossFunction* loss = e.robust ? new ceres::HuberLoss(params.huber_scale) : nullptr;
    problem.AddResidualBlock(cost, loss, q[e.from].data(), t[e.from].data(), q[e.to].data(), t[e.to].data());
  }
  for (int i = 0; i < n; ++i) {
    if (!problem.HasParameterBlock(q[i].data())) continue;  // node without edges
    problem.SetManifold(q[i].data(), &quaternion_manifold);
  }
  if (!problem.HasParameterBlock(q[fixed_node].data())) return {};
  problem.SetParameterBlockConstant(q[fixed_node].data());
  problem.SetParameterBlockConstant(t[fixed_node].data());

  ceres::Solver::Options options;
  options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
  options.sparse_linear_algebra_library_type = ceres::EIGEN_SPARSE;
  options.max_num_iterations = params.max_iterations;
  options.logging_type = ceres::SILENT;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);

  for (int i = 0; i < n; ++i) {
    const Eigen::Quaterniond qi(q[i][3], q[i][0], q[i][1], q[i][2]);
    T_world_nodes[i].linear() = qi.normalized().toRotationMatrix();
    T_world_nodes[i].translation() = Eigen::Vector3d(t[i][0], t[i][1], t[i][2]);
  }
  return {static_cast<int>(summary.iterations.size()), summary.initial_cost, summary.final_cost};
}

}  // namespace neuroslam
