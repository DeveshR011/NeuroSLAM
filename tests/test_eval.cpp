#include <cmath>

#include <gtest/gtest.h>

#include "eval/depth_metrics.hpp"
#include "eval/metrics.hpp"

using namespace neuroslam;

namespace {

Pose makePose(double yaw, const Eigen::Vector3d& t) {
  Pose T = Pose::Identity();
  T.linear() = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  T.translation() = t;
  return T;
}

/// Helix sampled at 8 Hz (exact binary timestamps), camera yawing along it.
Trajectory helix(int n) {
  Trajectory traj;
  for (int k = 0; k < n; ++k) {
    const double t = k * 0.125;
    traj.push_back({t, makePose(0.3 * t, {std::cos(t), std::sin(t), 0.1 * t})});
  }
  return traj;
}

}  // namespace

TEST(Ate, IsZeroForRigidlyTransformedCopy) {
  const Trajectory gt = helix(80);
  const Pose world_change = makePose(1.2, {5.0, -3.0, 0.7});
  Trajectory est = gt;
  for (auto& p : est) p.T_world_cam = world_change * p.T_world_cam;

  const AteResult ate = computeAte(est, gt);
  EXPECT_EQ(ate.pairs, gt.size());
  EXPECT_LT(ate.rmse_m, 1e-9);
  EXPECT_TRUE(ate.T_gt_est.isApprox(world_change.inverse(), 1e-9));
}

TEST(Ate, MeasuresScaleErrorWithoutCorrectingIt) {
  // A symmetric cross: the best rigid alignment of a 1.1x scaled copy is the
  // identity, leaving a 0.1 m residual at every point.
  Trajectory gt, est;
  const std::vector<Eigen::Vector3d> cross{{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}};
  for (std::size_t i = 0; i < cross.size(); ++i) {
    gt.push_back({static_cast<double>(i), makePose(0, cross[i])});
    est.push_back({static_cast<double>(i), makePose(0, 1.1 * cross[i])});
  }
  const AteResult ate = computeAte(est, gt);
  EXPECT_NEAR(ate.rmse_m, 0.1, 1e-9);
  EXPECT_NEAR(ate.max_m, 0.1, 1e-9);
}

TEST(Ate, Sim3AlignmentRecoversGlobalScale) {
  const Trajectory gt = helix(80);
  const Pose world_change = makePose(-0.8, {2.0, 1.0, -0.5});
  Trajectory est = gt;
  for (auto& p : est) {
    p.T_world_cam = world_change * p.T_world_cam;
    p.T_world_cam.translation() *= 1.5;  // estimate is 1.5x too large
  }

  const AteResult rigid = computeAte(est, gt);
  EXPECT_GT(rigid.rmse_m, 0.1);
  EXPECT_DOUBLE_EQ(rigid.scale, 1.0);

  const AteResult sim3 = computeAte(est, gt, 0.02, /*align_scale=*/true);
  EXPECT_LT(sim3.rmse_m, 1e-9);
  EXPECT_NEAR(sim3.scale, 1.0 / 1.5, 1e-9);
}

TEST(Ate, ThrowsWhenTrajectoriesDoNotOverlapInTime) {
  Trajectory gt = helix(10), est = helix(10);
  for (auto& p : est) p.timestamp += 100.0;
  EXPECT_THROW(computeAte(est, gt), std::runtime_error);
}

TEST(Rpe, IsInvariantToWorldFrame) {
  const Trajectory gt = helix(80);
  Trajectory est = gt;
  for (auto& p : est) p.T_world_cam = makePose(-0.4, {1, 2, 3}) * p.T_world_cam;

  const RpeResult rpe = computeRpe(est, gt);
  EXPECT_EQ(rpe.pairs, gt.size() - 8);  // pairs need a partner 1 s (8 samples) later
  EXPECT_LT(rpe.trans_rmse_m, 1e-9);
  EXPECT_LT(rpe.rot_rmse_deg, 1e-7);
}

TEST(DepthMetrics, ScaleErrorIsRemovedByMedianAlignment) {
  cv::Mat reference(4, 4, CV_32F);
  cv::randu(reference, 0.5, 4.0);
  reference.at<float>(0, 0) = 0.0f;  // invalid sensor pixel: ignored
  const cv::Mat predicted = reference * 1.1;

  const DepthMetrics raw = computeDepthMetrics(predicted, reference, false);
  EXPECT_EQ(raw.pixels, 15u);
  EXPECT_NEAR(raw.abs_rel, 0.1, 1e-6);
  EXPECT_DOUBLE_EQ(raw.delta1, 1.0);
  EXPECT_DOUBLE_EQ(raw.scale, 1.0);

  const DepthMetrics aligned = computeDepthMetrics(predicted, reference, true);
  EXPECT_NEAR(aligned.abs_rel, 0.0, 1e-6);
  EXPECT_NEAR(aligned.rmse_m, 0.0, 1e-5);
  EXPECT_NEAR(aligned.scale, 1.0 / 1.1, 1e-6);
}

TEST(DepthMetrics, InverseDepthAlignmentRemovesScaleAndShift) {
  // A relative model (MiDaS) predicts 3 / depth + 0.2: affine in inverse depth.
  cv::Mat reference(8, 8, CV_32F);
  cv::randu(reference, 0.5, 4.0);
  reference.at<float>(0, 0) = 0.0f;  // invalid sensor pixel: ignored by the fit
  cv::Mat inverse = inverseDepth(reference) * 3.0 + 0.2;
  inverse.at<float>(0, 0) = 0.2f;

  InverseDepthFit fit;
  const cv::Mat aligned = alignInverseDepth(inverse, reference, &fit);
  EXPECT_EQ(fit.pixels, 63u);
  EXPECT_NEAR(fit.scale, 1.0 / 3.0, 1e-5);
  EXPECT_NEAR(fit.shift, -0.2 / 3.0, 1e-5);
  const DepthMetrics m = computeDepthMetrics(aligned, reference, false);
  EXPECT_NEAR(m.abs_rel, 0.0, 1e-5);
  EXPECT_DOUBLE_EQ(m.delta1, 1.0);
}

TEST(Rpe, MeasuresDriftPerSecond) {
  // Ground truth moves at 1 m/s along x; the estimate at 1.1 m/s.
  Trajectory gt, est;
  for (int k = 0; k <= 40; ++k) {
    const double t = k * 0.125;
    gt.push_back({t, makePose(0, {t, 0, 0})});
    est.push_back({t, makePose(0, {1.1 * t, 0, 0})});
  }
  const RpeResult rpe = computeRpe(est, gt);
  EXPECT_NEAR(rpe.trans_rmse_m, 0.1, 1e-9);
  EXPECT_NEAR(rpe.rot_rmse_deg, 0.0, 1e-9);
}
