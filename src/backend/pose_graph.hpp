#pragma once

#include <vector>

#include "core/pose.hpp"

namespace neuroslam {

/// Relative-pose constraint T_from_to between two nodes of a pose graph.
struct PoseGraphEdge {
  int from = 0;
  int to = 0;
  Pose T_from_to = Pose::Identity();
  bool robust = false;  // Huber loss, for loop closures
};

struct PoseGraphParams {
  // Information matrix diag(1/sigma^2): the same for every edge, so only the
  // translation-vs-rotation balance and the loss matter.
  double sigma_translation_m = 0.02;
  double sigma_rotation_rad = 0.0175;  // 1 degree
  double huber_scale = 3.0;            // in sigmas, robust edges only
  int max_iterations = 50;
};

struct PoseGraphSummary {
  int iterations = 0;
  double initial_cost = 0.0;
  double final_cost = 0.0;
};

/// SE(3) pose-graph optimization (Ceres, Levenberg-Marquardt, sparse Cholesky).
/// `T_world_nodes` are refined in place; node `fixed_node` anchors the gauge.
/// Edge residual: [t_ab_est - t_ab_meas, 2 * vec(q_ab_meas^-1 * q_ab_est)],
/// whitened by the information matrix.
PoseGraphSummary optimizePoseGraph(std::vector<Pose>& T_world_nodes, const std::vector<PoseGraphEdge>& edges,
                                   int fixed_node = 0, const PoseGraphParams& params = {});

}  // namespace neuroslam
