#include <gtest/gtest.h>
#include <opencv2/calib3d.hpp>

#include "core/camera.hpp"
#include "core/latency.hpp"
#include "core/timestamps.hpp"

using namespace neuroslam;

TEST(BackProject, MatchesWorkedExampleFromSpec) {
  // u=400, v=300, fx=fy=500, cx=320, cy=240, Z=2  ->  P = (0.32, 0.24, 2.0)
  const CameraIntrinsics cam{500.0, 500.0, 320.0, 240.0, {}};
  const auto points = backProject(cam, {{400.0f, 300.0f}}, {2.0});
  ASSERT_EQ(points.size(), 1u);
  EXPECT_NEAR(points[0].x(), 0.32, 1e-6);
  EXPECT_NEAR(points[0].y(), 0.24, 1e-6);
  EXPECT_NEAR(points[0].z(), 2.0, 1e-12);
}

TEST(BackProject, InvertsDistortedProjection) {
  // TUM freiburg1 calibration: strong radial distortion.
  const CameraIntrinsics cam{517.3, 516.5, 318.6, 255.3, {0.2624, -0.9531, -0.0054, 0.0026, 1.1633}};
  std::vector<cv::Point3d> truth;
  for (double x = -0.5; x <= 0.5; x += 0.1)
    for (double y = -0.4; y <= 0.4; y += 0.1)
      for (double z : {0.5, 1.7, 4.0}) truth.emplace_back(x * z, y * z, z);

  std::vector<cv::Point2d> projected;
  cv::projectPoints(truth, cv::Vec3d::zeros(), cv::Vec3d::zeros(), cam.K(), cam.dist, projected);
  std::vector<cv::Point2f> pixels(projected.begin(), projected.end());
  std::vector<double> depths;
  for (const auto& p : truth) depths.push_back(p.z);

  const auto points = backProject(cam, pixels, depths);
  ASSERT_EQ(points.size(), truth.size());
  for (std::size_t i = 0; i < truth.size(); ++i) {
    EXPECT_NEAR(points[i].x(), truth[i].x, 1e-5) << "point " << i;
    EXPECT_NEAR(points[i].y(), truth[i].y, 1e-5) << "point " << i;
  }
}

TEST(BackProject, RejectsSizeMismatch) {
  const CameraIntrinsics cam{500.0, 500.0, 320.0, 240.0, {}};
  EXPECT_THROW(backProject(cam, {{1.0f, 1.0f}}, {}), std::invalid_argument);
}

TEST(AssociateTimestamps, PairsWithinThresholdOnly) {
  const auto pairs = associateTimestamps({1.00, 1.03, 1.07}, {0.99, 1.031, 1.10, 1.20}, 0.02);
  const std::vector<std::pair<std::size_t, std::size_t>> expected{{0, 0}, {1, 1}};
  EXPECT_EQ(pairs, expected);
}

TEST(AssociateTimestamps, IsOneToOneClosestFirst) {
  // Both a[0] and a[1] are within range of b[0]; the closer one (a[1]) wins.
  const auto pairs = associateTimestamps({1.000, 1.008}, {1.006}, 0.02);
  const std::vector<std::pair<std::size_t, std::size_t>> expected{{1, 0}};
  EXPECT_EQ(pairs, expected);
}

TEST(LatencyStats, NearestRankPercentiles) {
  LatencyStats stats;
  for (int i = 1; i <= 100; ++i) stats.add(i);
  EXPECT_DOUBLE_EQ(stats.mean(), 50.5);
  EXPECT_DOUBLE_EQ(stats.percentile(50), 50.0);
  EXPECT_DOUBLE_EQ(stats.percentile(95), 95.0);
  EXPECT_DOUBLE_EQ(stats.percentile(100), 100.0);
  EXPECT_DOUBLE_EQ(stats.percentile(0), 1.0);
  EXPECT_DOUBLE_EQ(LatencyStats{}.percentile(50), 0.0);
}
