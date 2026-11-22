#include <cmath>
#include <random>

#include <gtest/gtest.h>
#include <opencv2/calib3d.hpp>

#include "odometry/pnp.hpp"
#include "odometry/rgbd_odometry.hpp"

using namespace neuroslam;

namespace {

const CameraIntrinsics kFr1{517.3, 516.5, 318.6, 255.3, {0.2624, -0.9531, -0.0054, 0.0026, 1.1633}};

Pose makePose(const Eigen::Vector3d& axis_angle, const Eigen::Vector3d& t) {
  Pose T = Pose::Identity();
  if (axis_angle.norm() > 0) T.linear() = Eigen::AngleAxisd(axis_angle.norm(), axis_angle.normalized()).toRotationMatrix();
  T.translation() = t;
  return T;
}

cv::Point2f project(const CameraIntrinsics& cam, const Eigen::Vector3d& p) {
  std::vector<cv::Point3d> in{{p.x(), p.y(), p.z()}};
  std::vector<cv::Point2d> out;
  cv::projectPoints(in, cv::Vec3d::zeros(), cv::Vec3d::zeros(), cam.K(), cam.dist, out);
  return cv::Point2f(static_cast<float>(out[0].x), static_cast<float>(out[0].y));
}

/// Random 3D points in front of the camera, inside the central field of view.
std::vector<Eigen::Vector3d> randomScene(int n, std::mt19937& rng) {
  std::uniform_real_distribution<double> xy(-0.4, 0.4), depth(1.0, 4.0);
  std::vector<Eigen::Vector3d> points;
  for (int i = 0; i < n; ++i) {
    const double z = depth(rng);
    points.emplace_back(xy(rng) * z, xy(rng) * z, z);
  }
  return points;
}

void expectPoseNear(const Pose& actual, const Pose& expected, double tol) {
  EXPECT_LT((actual.translation() - expected.translation()).norm(), tol);
  EXPECT_LT(rotationAngle(actual.inverse() * expected), tol);
}

}  // namespace

TEST(EstimatePosePnp, RecoversKnownMotionDespiteOutliers) {
  std::mt19937 rng(1);
  const auto points_ref = randomScene(300, rng);
  const Pose T_cur_ref = makePose({0.02, -0.05, 0.03}, {0.05, -0.02, 0.10});

  std::vector<cv::Point2f> pixels;
  for (const auto& p : points_ref) pixels.push_back(project(kFr1, T_cur_ref * p));
  // Replace 25% of observations with random pixels.
  std::uniform_real_distribution<float> u(0.f, 640.f), v(0.f, 480.f);
  for (std::size_t i = 0; i < pixels.size(); i += 4) pixels[i] = {u(rng), v(rng)};

  const auto result = estimatePosePnp(points_ref, pixels, kFr1);
  ASSERT_TRUE(result.has_value());
  expectPoseNear(result->T_cur_ref, T_cur_ref, 1e-3);
  EXPECT_GE(result->inliers.size(), 220u);
}

TEST(EstimatePosePnp, FailsWithTooFewCorrespondences) {
  std::mt19937 rng(2);
  const auto points = randomScene(10, rng);
  std::vector<cv::Point2f> pixels;
  for (const auto& p : points) pixels.push_back(project(kFr1, p));
  EXPECT_FALSE(estimatePosePnp(points, pixels, kFr1).has_value());
}

// Renders synthetic "frames" (keypoints, descriptors, sparse depth) of a fixed
// landmark set seen from known camera poses. Tracking them exercises matching,
// back-projection, PnP, pose chaining and keyframe switching together.
class SyntheticScene {
 public:
  SyntheticScene() {
    std::mt19937 rng(3);
    landmarks_ = randomScene(400, rng);
    descriptors_.create(static_cast<int>(landmarks_.size()), 32, CV_8U);
    cv::randu(descriptors_, 0, 256);
  }

  std::pair<RgbdFrame, Features> render(const Pose& T_world_cam, std::uint64_t id) const {
    RgbdFrame frame;
    frame.id = id;
    frame.timestamp = static_cast<double>(id) / 30.0;
    frame.depth = cv::Mat::zeros(480, 640, CV_32F);
    Features features;
    for (std::size_t l = 0; l < landmarks_.size(); ++l) {
      const Eigen::Vector3d p_cam = T_world_cam.inverse() * landmarks_[l];
      const cv::Point2f px = project(kFr1, p_cam);
      if (p_cam.z() < 0.5 || px.x < 0 || px.y < 0 || px.x > 639 || px.y > 479) continue;
      features.keypoints.emplace_back(px, 1.0f);
      features.descriptors.push_back(descriptors_.row(static_cast<int>(l)));
      frame.depth.at<float>(cvRound(px.y), cvRound(px.x)) = static_cast<float>(p_cam.z());
    }
    return {frame, features};
  }

 private:
  std::vector<Eigen::Vector3d> landmarks_;
  cv::Mat descriptors_;
};

const std::vector<Pose> kPath{
    Pose::Identity(),
    makePose({0.0, 0.03, 0.0}, {0.04, 0.0, 0.02}),     // 4.5 cm from frame 0: no new keyframe
    makePose({0.01, 0.06, -0.01}, {0.09, -0.01, 0.05}),  // 10.3 cm from frame 0: keyframe
    makePose({0.01, 0.08, -0.01}, {0.12, -0.01, 0.06}),  // 3.2 cm from frame 2: tracked against it
};

TEST(RgbdOdometry, ReproducesSyntheticCameraPathWithKeyframes) {
  const SyntheticScene scene;
  RgbdOdometry odometry(kFr1);
  const std::vector<bool> expected_keyframe{true, false, true, false};
  for (std::size_t k = 0; k < kPath.size(); ++k) {
    const auto [frame, features] = scene.render(kPath[k], k);
    const TrackResult result = odometry.track(frame, features);
    EXPECT_EQ(result.status, k == 0 ? TrackStatus::Initialized : TrackStatus::Tracked) << "frame " << k;
    EXPECT_EQ(result.is_keyframe, expected_keyframe[k]) << "frame " << k;
    expectPoseNear(result.T_world_cam, kPath[k], 1e-3);
  }
}

TEST(RgbdOdometry, MatchesThroughAnInjectedMatcherWithKeypointPositions) {
  // Records what the odometry hands to the matcher, then matches by ratio test.
  struct RecordingMatcher final : FeatureMatcher {
    int calls = 0;
    bool positions_match = true;
    const std::vector<cv::KeyPoint>* current = nullptr;
    std::vector<cv::DMatch> match(const MatchInput& a, const MatchInput& b) override {
      ++calls;
      positions_match = positions_match && a.points.size() == static_cast<std::size_t>(a.descriptors.rows) &&
                        b.points.size() == current->size() && b.points.front() == current->front().pt;
      return RatioTestMatcher().match(a, b);
    }
  } matcher;
  const SyntheticScene scene;
  RgbdOdometry odometry(kFr1, {}, &matcher);
  for (std::size_t k = 0; k < kPath.size(); ++k) {
    const auto [frame, features] = scene.render(kPath[k], k);
    matcher.current = &features.keypoints;
    const TrackResult result = odometry.track(frame, features);
    expectPoseNear(result.T_world_cam, kPath[k], 1e-3);
  }
  EXPECT_EQ(matcher.calls, 3);  // every frame after the first
  EXPECT_TRUE(matcher.positions_match);
}

TEST(RgbdOdometry, FrameToFrameMakesEveryTrackedFrameAKeyframe) {
  const SyntheticScene scene;
  RgbdOdometry odometry(kFr1, OdometryParams::frameToFrame());
  for (std::size_t k = 0; k < kPath.size(); ++k) {
    const auto [frame, features] = scene.render(kPath[k], k);
    const TrackResult result = odometry.track(frame, features);
    EXPECT_TRUE(result.is_keyframe) << "frame " << k;
    expectPoseNear(result.T_world_cam, kPath[k], 1e-3);
  }
}

TEST(RgbdOdometry, DepthEdgeThresholdSkipsKeypointsOnOcclusionBoundaries) {
  // Background plane at 2 m with a 1 m foreground square; one depth hole.
  RgbdFrame frame;
  frame.depth = cv::Mat(480, 640, CV_32F, cv::Scalar(2.0f));
  frame.depth(cv::Rect(280, 200, 80, 80)).setTo(1.0f);
  frame.depth.at<float>(400, 101) = 0.0f;

  Features features;
  for (float y : {60.f, 100.f, 140.f})
    for (float x = 50.f; x <= 590.f; x += 40.f) features.keypoints.emplace_back(cv::Point2f(x, y), 1.0f);  // 42 smooth
  for (const cv::Point2f& p : {cv::Point2f(320, 240), cv::Point2f(300, 220), cv::Point2f(340, 260)})
    features.keypoints.emplace_back(p, 1.0f);  // 3 inside the square
  for (float y = 210.f; y <= 270.f; y += 10.f) {
    features.keypoints.emplace_back(cv::Point2f(280.f, y), 1.0f);  // 14 on the square's left/right edges
    features.keypoints.emplace_back(cv::Point2f(359.f, y), 1.0f);
  }
  features.keypoints.emplace_back(cv::Point2f(100.f, 400.f), 1.0f);  // next to the hole
  features.descriptors.create(static_cast<int>(features.keypoints.size()), 32, CV_8U);
  cv::randu(features.descriptors, 0, 256);

  auto correspondences = [&](double threshold) {
    OdometryParams params;
    params.depth_edge_threshold = threshold;
    RgbdOdometry odometry(kFr1, params);
    odometry.track(frame, features);
    return odometry.track(frame, features).correspondences;  // identical frame: every keypoint matches
  };
  EXPECT_EQ(correspondences(0.0), 60);
  EXPECT_EQ(correspondences(0.05), 45);
}

// Tracks kPath with each frame's depth multiplied by `depth_factor[k]`, like a
// depth network whose scale changes during the sequence.
std::vector<TrackResult> trackWithDepthFactors(const OdometryParams& params, const std::vector<double>& depth_factor) {
  const SyntheticScene scene;
  RgbdOdometry odometry(kFr1, params);
  std::vector<TrackResult> results;
  for (std::size_t k = 0; k < kPath.size(); ++k) {
    auto [frame, features] = scene.render(kPath[k], k);
    frame.depth *= depth_factor[k];
    results.push_back(odometry.track(frame, features));
  }
  return results;
}

TEST(RgbdOdometry, EstimatesEachFramesDepthScaleAgainstTheKeyframe) {
  // Frame 1 reads 25% too far: the keyframe's points say it should be scaled by 0.8.
  const auto results = trackWithDepthFactors({}, {1.0, 1.25, 1.0, 1.0});
  EXPECT_EQ(results[0].depth_scale_estimate, 0.0);  // the first frame defines the scale
  EXPECT_NEAR(results[1].depth_scale_estimate, 0.8, 1e-3);
  EXPECT_NEAR(results[2].depth_scale_estimate, 1.0, 1e-3);
  for (const TrackResult& r : results) EXPECT_EQ(r.depth_scale, 1.0);  // estimated, not applied
  expectPoseNear(results[1].T_world_cam, kPath[1], 1e-3);              // tracking uses keyframe depth only

  OdometryParams strict;
  strict.depth_scale_min_samples = 100000;
  EXPECT_EQ(trackWithDepthFactors(strict, {1.0, 1.25, 1.0, 1.0})[1].depth_scale_estimate, 0.0);
}

TEST(RgbdOdometry, DepthScaleAlignmentKeepsANewKeyframeAtTheMapScale) {
  // From frame 2 (a keyframe) on, depth reads 30% too far. Unaligned, frame 3 is
  // tracked against points 30% too far away, so its motion from frame 2 comes out
  // 30% too long; aligned, frame 2's depth is rescaled by 1/1.3 first.
  const std::vector<double> factors{1.0, 1.0, 1.3, 1.3};
  const auto raw = trackWithDepthFactors({}, factors);
  ASSERT_TRUE(raw[2].is_keyframe);
  const double raw_error = (raw[3].T_world_cam.translation() - kPath[3].translation()).norm();
  EXPECT_GT(raw_error, 0.005);

  OdometryParams params;
  params.depth_scale_alignment = 1.0;
  const auto aligned = trackWithDepthFactors(params, factors);
  ASSERT_TRUE(aligned[2].is_keyframe);
  EXPECT_NEAR(aligned[2].depth_scale, 1.0 / 1.3, 1e-3);
  EXPECT_NEAR(aligned[3].depth_scale_estimate, 1.0 / 1.3, 1e-3);  // frame 3 has the same raw scale
  for (std::size_t k = 0; k < kPath.size(); ++k) expectPoseNear(aligned[k].T_world_cam, kPath[k], 1e-3);
}

TEST(RgbdOdometry, PartialDepthScaleAlignmentAppliesAFractionalPowerOfTheEstimate) {
  // Alignment A < 1 rescales a new keyframe by estimate^A: part of the way to the
  // map's scale. The estimate itself is unaffected.
  OdometryParams params;
  params.depth_scale_alignment = 0.5;
  const auto half = trackWithDepthFactors(params, {1.0, 1.0, 1.3, 1.3});
  ASSERT_TRUE(half[2].is_keyframe);
  EXPECT_NEAR(half[2].depth_scale_estimate, 1.0 / 1.3, 1e-3);
  EXPECT_NEAR(half[2].depth_scale, std::sqrt(1.0 / 1.3), 1e-3);
  // Frame 3 sees keyframe 2's depth at 1.3 / sqrt(1.3) of its own.
  EXPECT_NEAR(half[3].depth_scale_estimate, 1.0 / std::sqrt(1.3), 1e-3);
}

TEST(RgbdOdometry, ReportsLostWithLastPoseWhenNothingMatches) {
  const SyntheticScene scene;
  RgbdOdometry odometry(kFr1);
  const auto [first, first_features] = scene.render(kPath[0], 0);
  odometry.track(first, first_features);
  const auto [second, second_features] = scene.render(kPath[1], 1);
  odometry.track(second, second_features);

  RgbdFrame empty = second;
  const TrackResult result = odometry.track(empty, Features{});
  EXPECT_EQ(result.status, TrackStatus::Lost);
  EXPECT_FALSE(result.is_keyframe);
  expectPoseNear(result.T_world_cam, kPath[1], 1e-3);
}
