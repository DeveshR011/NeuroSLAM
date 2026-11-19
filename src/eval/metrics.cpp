#include "eval/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include "core/timestamps.hpp"

namespace neuroslam {
namespace {

struct PosePair {
  double timestamp;
  Pose estimate;
  Pose groundtruth;
};

std::vector<PosePair> associatePoses(const Trajectory& estimate, const Trajectory& groundtruth, double max_dt) {
  std::vector<double> est_t, gt_t;
  for (const auto& p : estimate) est_t.push_back(p.timestamp);
  for (const auto& p : groundtruth) gt_t.push_back(p.timestamp);

  std::vector<PosePair> pairs;
  for (const auto& [i, j] : associateTimestamps(est_t, gt_t, max_dt)) {
    pairs.push_back({estimate[i].timestamp, estimate[i].T_world_cam, groundtruth[j].T_world_cam});
  }
  return pairs;
}

}  // namespace

AteResult computeAte(const Trajectory& estimate, const Trajectory& groundtruth, double max_dt, bool align_scale) {
  const auto pairs = associatePoses(estimate, groundtruth, max_dt);
  if (pairs.size() < 3) throw std::runtime_error("computeAte: fewer than 3 associated poses");

  const auto n = static_cast<Eigen::Index>(pairs.size());
  Eigen::Matrix3Xd est(3, n), gt(3, n);
  for (Eigen::Index k = 0; k < n; ++k) {
    est.col(k) = pairs[k].estimate.translation();
    gt.col(k) = pairs[k].groundtruth.translation();
  }

  AteResult result;
  result.pairs = pairs.size();
  const Eigen::Matrix4d similarity = Eigen::umeyama(est, gt, align_scale);
  result.scale = align_scale ? similarity.block<3, 1>(0, 0).norm() : 1.0;
  result.T_gt_est.linear() = similarity.topLeftCorner<3, 3>() / result.scale;
  result.T_gt_est.translation() = similarity.topRightCorner<3, 1>();

  double sum_sq = 0.0;
  for (Eigen::Index k = 0; k < n; ++k) {
    const Eigen::Vector3d aligned = similarity.topLeftCorner<3, 3>() * est.col(k) + similarity.topRightCorner<3, 1>();
    const double err = (gt.col(k) - aligned).norm();
    sum_sq += err * err;
    result.max_m = std::max(result.max_m, err);
  }
  result.rmse_m = std::sqrt(sum_sq / static_cast<double>(n));
  return result;
}

RpeResult computeRpe(const Trajectory& estimate, const Trajectory& groundtruth, double delta_s, double max_dt) {
  const auto pairs = associatePoses(estimate, groundtruth, max_dt);

  RpeResult result;
  double sum_sq_t = 0.0, sum_sq_r = 0.0;
  for (std::size_t i = 0; i < pairs.size(); ++i) {
    // First associated pose at least delta_s later.
    const auto j_it = std::lower_bound(pairs.begin() + static_cast<std::ptrdiff_t>(i), pairs.end(),
                                       pairs[i].timestamp + delta_s,
                                       [](const PosePair& p, double t) { return p.timestamp < t; });
    if (j_it == pairs.end()) break;
    const PosePair& a = pairs[i];
    const PosePair& b = *j_it;

    const Pose gt_motion = a.groundtruth.inverse() * b.groundtruth;
    const Pose est_motion = a.estimate.inverse() * b.estimate;
    const Pose error = gt_motion.inverse() * est_motion;

    const double t_err = error.translation().norm();
    const double r_err = rotationAngle(error);
    sum_sq_t += t_err * t_err;
    sum_sq_r += r_err * r_err;
    ++result.pairs;
  }
  if (result.pairs > 0) {
    result.trans_rmse_m = std::sqrt(sum_sq_t / static_cast<double>(result.pairs));
    result.rot_rmse_deg = std::sqrt(sum_sq_r / static_cast<double>(result.pairs)) * 180.0 / std::numbers::pi;
  }
  return result;
}

}  // namespace neuroslam
