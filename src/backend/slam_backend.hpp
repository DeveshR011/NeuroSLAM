#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "backend/bow.hpp"
#include "backend/bundle_adjustment.hpp"
#include "backend/pose_graph.hpp"
#include "core/camera.hpp"
#include "core/latency.hpp"
#include "core/pose.hpp"
#include "features/features.hpp"
#include "features/matcher.hpp"
#include "odometry/pnp.hpp"
#include "odometry/rgbd_odometry.hpp"

namespace neuroslam {

/// A new keyframe from the tracker.
struct KeyframeInput {
  std::uint64_t id = 0;  // frame id
  double timestamp = 0.0;
  Features features;
  cv::Mat depth;                   // CV_32F metres, registered to the image
  std::uint64_t reference_id = 0;  // keyframe it was tracked against; == id for the first one
  Pose T_ref_kf = Pose::Identity();
};

struct BackendParams {
  int ba_window = 8;  // newest keyframes refined by local BA; < 2 disables it

  bool loop_closure = true;       // also needs a vocabulary
  double loop_min_age_s = 10.0;   // candidates must be at least this much older
  double loop_score_ratio = 0.3;  // BoW score >= ratio * score against the previous keyframe
  int loop_candidates = 3;        // best-scoring candidates checked geometrically
  int loop_min_inliers = 50;      // PnP-RANSAC inliers to accept a loop

  float match_ratio = 0.8f;
  double min_depth_m = 0.1;
  double max_depth_m = 6.0;
  PnpParams pnp;
  BaParams ba;
  PoseGraphParams pose_graph;
};

struct LoopClosure {
  std::uint64_t query_id = 0;  // the new keyframe
  std::uint64_t match_id = 0;  // the older keyframe it re-observes
  double score = 0.0;          // BoW similarity
  int inliers = 0;
  Pose T_match_query = Pose::Identity();
};

struct BackendTiming {
  LatencyStats window_matching_ms;  // per keyframe
  LatencyStats bundle_adjustment_ms;
  LatencyStats loop_detection_ms;  // BoW + geometric verification
  LatencyStats pose_graph_ms;      // per accepted loop
};

/// Keyframe SLAM backend. Each new keyframe is
///  1. placed by chaining the tracker's relative pose onto its (corrected)
///     reference keyframe, which adds an odometry edge to the pose graph;
///  2. matched against the other keyframes of the local window, and the
///     window refined by bundle adjustment (oldest keyframe fixed);
///  3. checked for loop closure: BoW candidates older than loop_min_age_s,
///     verified by PnP-RANSAC with the candidate's depth. An accepted loop
///     adds a robust edge and triggers a full pose-graph optimization.
/// The tracker is never corrected; frames are re-anchored on corrected
/// keyframes through TrackResult::reference_id / T_ref_cam. Not thread-safe.
class SlamBackend {
 public:
  /// `vocabulary` may be null (no loop closure); it must outlive the backend.
  /// `matcher` (not owned, may be null) replaces the ratio test
  /// (BackendParams::match_ratio) for window and loop matching.
  SlamBackend(const CameraIntrinsics& camera, const Vocabulary* vocabulary, const BackendParams& params = {},
              FeatureMatcher* matcher = nullptr);

  void addKeyframe(const KeyframeInput& keyframe);

  std::optional<Pose> keyframePose(std::uint64_t id) const;

  /// A tracked frame's corrected pose: a keyframe's own optimized pose,
  /// otherwise its reference keyframe's optimized pose composed with the
  /// tracked relative pose. Unknown references keep the odometry pose.
  Pose correctedPose(std::uint64_t frame_id, const TrackResult& result) const;
  std::size_t keyframeCount() const { return keyframes_.size(); }
  const std::vector<LoopClosure>& loopClosures() const { return loops_; }
  const BackendTiming& timing() const { return timing_; }

 private:
  struct Keyframe {
    std::uint64_t id = 0;
    double timestamp = 0.0;
    std::vector<cv::Point2f> pixels;
    std::vector<double> depth;  // per keypoint, 0 = none; the depth image is not kept
    cv::Mat descriptors;
    Pose T_world_cam = Pose::Identity();
    BowVector bow;
  };
  struct KeypointMatches {
    Pose T_newer_older = Pose::Identity();
    std::vector<std::pair<int, int>> keypoints;  // (older keypoint, newer keypoint), PnP inliers
  };
  struct WindowPair {
    int older = 0;
    int newer = 0;
    std::vector<std::pair<int, int>> keypoints;
  };

  std::optional<KeypointMatches> verifyPair(const Keyframe& older, const Keyframe& newer, int min_inliers) const;
  void localBundleAdjustment();
  void detectLoop(int index);

  CameraIntrinsics camera_;
  const Vocabulary* vocabulary_;
  BackendParams params_;
  FeatureMatcher* matcher_;

  std::vector<Keyframe> keyframes_;
  std::unordered_map<std::uint64_t, int> index_of_;
  std::vector<PoseGraphEdge> edges_;  // odometry and loop edges
  std::vector<int> odometry_edge_;    // per keyframe: its odometry edge, -1 for the first
  std::vector<WindowPair> window_pairs_;
  BowDatabase bow_db_;  // entry i == keyframe i
  std::vector<LoopClosure> loops_;
  BackendTiming timing_;
};

}  // namespace neuroslam
