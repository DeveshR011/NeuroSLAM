#pragma once

#include <cstddef>

#include "core/pose.hpp"

namespace neuroslam {

struct AteResult {
  double rmse_m = 0.0;
  double max_m = 0.0;
  std::size_t pairs = 0;
  // Alignment applied to the estimate: p_gt ~ scale * R * p_est + t,
  // with (R, t) = T_gt_est. scale is 1 unless align_scale was requested.
  Pose T_gt_est = Pose::Identity();
  double scale = 1.0;
};

/// Absolute trajectory error, TUM protocol: associate timestamps (<= max_dt),
/// align estimated positions to ground truth (Umeyama/Horn) and report the
/// translational residuals. The default rigid SE(3) alignment matches TUM's
/// evaluate_ate.py; `align_scale` uses a Sim(3) alignment instead, the usual
/// protocol for monocular systems whose global scale is unobservable.
/// Both trajectories must be sorted by time. Throws if fewer than 3 poses associate.
AteResult computeAte(const Trajectory& estimate, const Trajectory& groundtruth, double max_dt = 0.02,
                     bool align_scale = false);

struct RpeResult {
  double trans_rmse_m = 0.0;
  double rot_rmse_deg = 0.0;
  std::size_t pairs = 0;
};

/// Relative pose error over a fixed time window (drift per `delta_s` seconds),
/// equivalent to TUM's `evaluate_rpe.py --fixed_delta --delta 1 --delta_unit s`.
/// For associated poses i and j (t_j ~ t_i + delta_s) the error is
/// E = (G_i^-1 G_j)^-1 (P_i^-1 P_j), with G ground truth and P the estimate.
RpeResult computeRpe(const Trajectory& estimate, const Trajectory& groundtruth, double delta_s = 1.0,
                     double max_dt = 0.02);

}  // namespace neuroslam
