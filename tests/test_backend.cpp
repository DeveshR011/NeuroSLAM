#include <cmath>
#include <random>
#include <sstream>

#include <gtest/gtest.h>
#include <opencv2/calib3d.hpp>

#include "backend/bow.hpp"
#include "backend/bundle_adjustment.hpp"
#include "backend/pose_graph.hpp"
#include "backend/slam_backend.hpp"

using namespace neuroslam;

namespace {

const CameraIntrinsics kFr1{517.3, 516.5, 318.6, 255.3, {0.2624, -0.9531, -0.0054, 0.0026, 1.1633}};

Pose makePose(const Eigen::Vector3d& axis_angle, const Eigen::Vector3d& t) {
  Pose T = Pose::Identity();
  if (axis_angle.norm() > 0) T.linear() = Eigen::AngleAxisd(axis_angle.norm(), axis_angle.normalized()).toRotationMatrix();
  T.translation() = t;
  return T;
}

cv::Point2f project(const Eigen::Vector3d& p_cam) {
  std::vector<cv::Point3d> in{{p_cam.x(), p_cam.y(), p_cam.z()}};
  std::vector<cv::Point2d> out;
  cv::projectPoints(in, cv::Vec3d::zeros(), cv::Vec3d::zeros(), kFr1.K(), kFr1.dist, out);
  return cv::Point2f(static_cast<float>(out[0].x), static_cast<float>(out[0].y));
}

double maxTranslationError(const std::vector<Pose>& a, const std::vector<Pose>& b) {
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, (a[i].translation() - b[i].translation()).norm());
  return worst;
}

cv::Mat randomBinary(int rows, std::mt19937& rng) {
  cv::Mat d(rows, 32, CV_8U);
  std::uniform_int_distribution<int> byte(0, 255);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < 32; ++c) d.at<std::uint8_t>(r, c) = static_cast<std::uint8_t>(byte(rng));
  return d;
}

/// Flips `bits` random bits in every descriptor row.
cv::Mat withNoise(const cv::Mat& d, int bits, std::mt19937& rng) {
  cv::Mat noisy = d.clone();
  std::uniform_int_distribution<int> bit(0, 255);
  for (int r = 0; r < d.rows; ++r)
    for (int k = 0; k < bits; ++k) {
      const int b = bit(rng);
      noisy.at<std::uint8_t>(r, b / 8) ^= static_cast<std::uint8_t>(1 << (b % 8));
    }
  return noisy;
}

}  // namespace

TEST(Bow, UnpackedBinaryDescriptorsGiveHammingAsSquaredL2) {
  std::mt19937 rng(1);
  const cv::Mat d = randomBinary(2, rng);
  const cv::Mat f = descriptorsAsFloat(d);
  ASSERT_EQ(f.cols, 256);
  EXPECT_DOUBLE_EQ(cv::norm(f.row(0), f.row(1), cv::NORM_L2SQR), cv::norm(d.row(0), d.row(1), cv::NORM_HAMMING));
}

TEST(Bow, VocabularyRecognizesANoisyCopyAndSurvivesSaveLoad) {
  std::mt19937 rng(2);
  std::vector<cv::Mat> images;
  for (int i = 0; i < 20; ++i) images.push_back(randomBinary(200, rng));
  const Vocabulary vocab = Vocabulary::train(images, {10, 3, 10});
  EXPECT_GT(vocab.wordCount(), 300);

  const BowVector v0 = vocab.transform(images[0]);
  EXPECT_NEAR(bowScore(v0, v0), 1.0, 1e-5);
  const BowVector noisy = vocab.transform(withNoise(images[0], 8, rng));
  EXPECT_GT(bowScore(v0, noisy), 2.0 * bowScore(v0, vocab.transform(images[1])));

  BowDatabase db;
  for (const cv::Mat& image : images) db.add(vocab.transform(image));
  const auto ranked = db.query(noisy, db.size());
  ASSERT_FALSE(ranked.empty());
  EXPECT_EQ(ranked.front().first, 0);
  EXPECT_TRUE(db.query(noisy, 0).empty());

  std::stringstream buffer;
  vocab.save(buffer);
  const Vocabulary loaded = Vocabulary::load(buffer);
  EXPECT_EQ(loaded.wordCount(), vocab.wordCount());
  EXPECT_EQ(loaded.transform(images[3]), vocab.transform(images[3]));
}

namespace {

/// Camera on a circle of radius 1 m, yawing to stay tangent; `n` poses.
std::vector<Pose> circlePath(int n) {
  std::vector<Pose> poses;
  for (int i = 0; i < n; ++i) {
    const double a = 2.0 * 3.14159265358979 * i / n;
    poses.push_back(makePose({0.0, -a, 0.0}, {std::cos(a), 0.0, std::sin(a)}));
  }
  return poses;
}

}  // namespace

TEST(PoseGraph, ConvergesToExactEdgesFromPerturbedStart) {
  const auto gt = circlePath(12);
  std::vector<PoseGraphEdge> edges;
  for (int i = 0; i < 12; ++i) edges.push_back({i, (i + 1) % 12, gt[i].inverse() * gt[(i + 1) % 12], false});
  std::vector<Pose> poses = gt;
  for (int i = 1; i < 12; ++i) poses[i] = poses[i] * makePose({0.02, -0.03, 0.01}, {0.05, -0.04, 0.03});

  optimizePoseGraph(poses, edges);
  EXPECT_LT(maxTranslationError(poses, gt), 1e-6);
}

TEST(PoseGraph, LoopEdgeRemovesMostOfTheOdometryDrift) {
  const auto gt = circlePath(24);
  const Pose bias = makePose({0.0, 0.01, 0.0}, {0.01, 0.0, 0.0});  // per-step odometry error
  std::vector<PoseGraphEdge> edges;
  std::vector<Pose> chained{gt[0]};
  for (int i = 0; i + 1 < 24; ++i) {
    const Pose measured = gt[i].inverse() * gt[i + 1] * bias;
    edges.push_back({i, i + 1, measured, false});
    chained.push_back(chained.back() * measured);
  }
  edges.push_back({0, 23, gt[0].inverse() * gt[23], true});  // the loop, measured exactly

  std::vector<Pose> optimized = chained;
  optimizePoseGraph(optimized, edges);
  // The loop pins the end to the start; systematic drift can only be spread
  // along the chain, so the middle keeps part of it.
  const double end_before = (chained.back().translation() - gt.back().translation()).norm();
  const double end_after = (optimized.back().translation() - gt.back().translation()).norm();
  EXPECT_GT(end_before, 0.2);
  EXPECT_LT(end_after, 0.1 * end_before);
  EXPECT_LT(maxTranslationError(optimized, gt), 0.5 * maxTranslationError(chained, gt));
}

TEST(BundleAdjustment, RecoversPerturbedCamerasFromExactObservations) {
  std::mt19937 rng(4);
  std::uniform_real_distribution<double> xy(-1.0, 1.0), depth(1.5, 4.0);
  std::vector<Pose> gt;
  for (int i = 0; i < 5; ++i) gt.push_back(makePose({0.0, 0.03 * i, 0.0}, {0.05 * i, 0.0, 0.02 * i}));
  std::vector<Eigen::Vector3d> landmarks_gt;
  for (int i = 0; i < 300; ++i) {
    const double z = depth(rng);
    landmarks_gt.emplace_back(0.4 * xy(rng) * z, 0.3 * xy(rng) * z, z);
  }

  std::vector<BaObservation> observations;
  for (int c = 0; c < 5; ++c)
    for (int l = 0; l < 300; ++l) {
      const Eigen::Vector3d p_cam = gt[c].inverse() * landmarks_gt[l];
      const cv::Point2f px = project(p_cam);
      if (px.x < 0 || px.y < 0 || px.x > 639 || px.y > 479) continue;
      // Every other landmark has measured depth; the rest constrain by reprojection only.
      observations.push_back({c, l, Eigen::Vector2d(px.x, px.y), l % 2 == 0 ? p_cam.z() : 0.0});
    }

  std::vector<Pose> cams = gt;
  for (int c = 1; c < 5; ++c) cams[c] = cams[c] * makePose({0.01, -0.02, 0.015}, {0.03, 0.02, -0.03});
  std::vector<Eigen::Vector3d> landmarks = landmarks_gt;
  std::normal_distribution<double> noise(0.0, 0.03);
  for (auto& p : landmarks) p += Eigen::Vector3d(noise(rng), noise(rng), noise(rng));

  BaParams params;
  params.max_iterations = 50;
  const BaSummary summary =
      bundleAdjust(cams, {true, false, false, false, false}, landmarks, observations, kFr1, params);
  EXPECT_LT(summary.final_cost, 1e-6 * summary.initial_cost);
  EXPECT_LT(maxTranslationError(cams, gt), 1e-4);
}

namespace {

/// Landmarks with random binary descriptors on a wall 2-4 m ahead; renders
/// keyframes (keypoints, descriptors, sparse depth) from given poses.
class WallScene {
 public:
  WallScene() {
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> x(-2.5, 3.0), y(-1.5, 1.5), z(2.0, 4.0);
    for (int i = 0; i < 1200; ++i) landmarks_.emplace_back(x(rng), y(rng), z(rng));
    descriptors_ = randomBinary(static_cast<int>(landmarks_.size()), rng);
  }

  KeyframeInput render(const Pose& T_world_cam, std::uint64_t id, double timestamp) const {
    KeyframeInput kf;
    kf.id = id;
    kf.timestamp = timestamp;
    kf.depth = cv::Mat::zeros(480, 640, CV_32F);
    for (std::size_t l = 0; l < landmarks_.size(); ++l) {
      const Eigen::Vector3d p = T_world_cam.inverse() * landmarks_[l];
      if (p.z() < 0.5) continue;
      const cv::Point2f px = project(p);
      if (px.x < 1 || px.y < 1 || px.x > 638 || px.y > 478) continue;
      kf.features.keypoints.emplace_back(px, 1.0f);
      kf.features.descriptors.push_back(descriptors_.row(static_cast<int>(l)));
      kf.depth.at<float>(cvRound(px.y), cvRound(px.x)) = static_cast<float>(p.z());
    }
    return kf;
  }

  std::vector<cv::Mat> trainingImages() const {
    std::vector<cv::Mat> images;
    for (int r = 0; r + 100 <= descriptors_.rows; r += 100) images.push_back(descriptors_.rowRange(r, r + 100));
    return images;
  }

 private:
  std::vector<Eigen::Vector3d> landmarks_;
  cv::Mat descriptors_;
};

/// Out and back along x in 10 cm steps: 0, 0.1, ..., 0.5, ..., 0.1, 0.
std::vector<Pose> outAndBack() {
  std::vector<Pose> path;
  for (int i = 0; i <= 10; ++i) path.push_back(makePose({0.0, 0.0, 0.0}, {0.1 * (i <= 5 ? i : 10 - i), 0.0, 0.0}));
  return path;
}

/// Feeds the path to the backend with odometry that drifts 2 cm in y per step.
std::vector<Pose> runWithDrift(SlamBackend& backend, const WallScene& scene, const std::vector<Pose>& gt,
                               std::vector<Pose>* odometry = nullptr) {
  const Pose drift = makePose({0.0, 0.0, 0.0}, {0.0, 0.02, 0.0});
  Pose T_world_odom = gt[0];
  for (std::size_t i = 0; i < gt.size(); ++i) {
    KeyframeInput kf = scene.render(gt[i], i, static_cast<double>(i));
    kf.reference_id = i == 0 ? 0 : i - 1;
    kf.T_ref_kf = i == 0 ? Pose::Identity() : gt[i - 1].inverse() * gt[i] * drift;
    if (i > 0) T_world_odom = T_world_odom * kf.T_ref_kf;
    if (odometry) odometry->push_back(T_world_odom);
    backend.addKeyframe(kf);
  }
  std::vector<Pose> corrected;
  for (std::size_t i = 0; i < gt.size(); ++i) corrected.push_back(*backend.keyframePose(i));
  return corrected;
}

}  // namespace

TEST(SlamBackend, LoopClosureOnRevisitRemovesDrift) {
  const WallScene scene;
  const Vocabulary vocab = Vocabulary::train(scene.trainingImages(), {8, 3, 10});
  BackendParams params;
  params.ba_window = 0;  // isolate the loop closure
  params.loop_min_age_s = 4.0;
  SlamBackend backend(kFr1, &vocab, params);

  const auto gt = outAndBack();
  std::vector<Pose> odometry;
  const auto corrected = runWithDrift(backend, scene, gt, &odometry);

  ASSERT_FALSE(backend.loopClosures().empty());
  for (const LoopClosure& loop : backend.loopClosures()) EXPECT_GE(loop.inliers, params.loop_min_inliers);
  EXPECT_NEAR((odometry.back().translation() - gt.back().translation()).norm(), 0.20, 1e-9);
  EXPECT_LT((corrected.back().translation() - gt.back().translation()).norm(), 0.02);
}

TEST(SlamBackend, LocalBundleAdjustmentCorrectsDriftWithoutLoops) {
  const WallScene scene;
  BackendParams params;
  params.ba_window = 4;
  SlamBackend backend(kFr1, nullptr, params);

  const auto gt = outAndBack();
  std::vector<Pose> odometry;
  const auto corrected = runWithDrift(backend, scene, gt, &odometry);
  EXPECT_TRUE(backend.loopClosures().empty());
  // Exact observations: BA relative motion is exact, so drift cannot build up.
  EXPECT_LT(maxTranslationError(corrected, gt), 1e-3);
  EXPECT_GT(maxTranslationError(odometry, gt), 0.15);
}

TEST(SlamBackend, CorrectedPoseReanchorsFramesOnTheirKeyframe) {
  const WallScene scene;
  SlamBackend backend(kFr1, nullptr, BackendParams{.ba_window = 0});
  backend.addKeyframe(scene.render(Pose::Identity(), 7, 0.0));

  TrackResult frame;
  frame.reference_id = 7;
  frame.T_ref_cam = makePose({0.0, 0.1, 0.0}, {0.05, 0.0, 0.0});
  frame.T_world_cam = makePose({0.0, 0.0, 0.0}, {9.0, 9.0, 9.0});  // ignored: the reference is known
  EXPECT_TRUE(backend.correctedPose(8, frame).isApprox(frame.T_ref_cam));

  frame.reference_id = 99;  // unknown reference: odometry pose
  EXPECT_TRUE(backend.correctedPose(8, frame).isApprox(frame.T_world_cam));
}
