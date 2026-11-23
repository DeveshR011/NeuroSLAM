#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "core/camera.hpp"
#include "core/frame.hpp"
#include "core/pose.hpp"
#include "features/features.hpp"
#include "features/matcher.hpp"
#include "mapping/registration.hpp"
#include "odometry/pnp.hpp"

namespace neuroslam {

/// Geometric tracking with the depth images (OdometryParams::icp_mode).
enum class IcpMode {
  Off,     // PnP on feature matches only
  Refine,  // PnP, then ICP of this frame's depth against the keyframe's, from the PnP pose
  Only     // no feature matching: ICP from a constant-velocity guess
};

struct OdometryParams {
  float match_ratio = 0.8f;
  double min_depth_m = 0.1;  // Kinect depth outside this range is unreliable
  double max_depth_m = 6.0;

  // Skip keyframe keypoints on depth edges: if the 3x3 depth window around a
  // keypoint has a hole or spans more than this fraction of its depth, the
  // nearest-pixel lookup may have hit the background. 0 disables the check.
  double depth_edge_threshold = 0.0;

  // A tracked frame becomes the new keyframe (tracking reference) once it has
  // moved this far from the current keyframe, or when it tracked with few
  // inliers. All zeros = every frame is a keyframe (frame-to-frame odometry).
  double keyframe_translation_m = 0.10;
  double keyframe_rotation_deg = 10.0;
  int keyframe_min_inliers = 150;

  PnpParams pnp;

  // Rescale each new keyframe's depth by estimate^alignment before it becomes
  // the tracking reference (TrackResult::depth_scale). 1 chains every
  // keyframe to the first one's scale, so estimation errors accumulate; below
  // 1, each keyframe is also pulled back toward its depth's own scale. 0 = off.
  // For network depth, whose scale varies from frame to frame.
  double depth_scale_alignment = 0.0;
  int depth_scale_min_samples = 20;  // PnP inliers with valid depth in the current frame

  // ICP against the keyframe. Both clouds are the depth image sampled every
  // icp_stride pixels and voxel-downsampled to icp_voxel_m, in camera
  // coordinates; the keyframe's is built once, with its normals.
  IcpMode icp_mode = IcpMode::Off;
  IcpParams icp;
  int icp_stride = 4;
  double icp_voxel_m = 0.02;
  double icp_min_fitness = 0.3;       // fewer matched points: rejected (Refine) or lost (Only)
  double icp_keyframe_fitness = 0.6;  // Only: a new keyframe below this (PnP uses keyframe_min_inliers)

  // Fill TrackResult::inlier_matches (for display; costs a copy per frame).
  bool record_matches = false;

  static OdometryParams frameToFrame() {
    OdometryParams p;
    p.keyframe_translation_m = 0.0;
    p.keyframe_rotation_deg = 0.0;
    return p;
  }
};

enum class TrackStatus {
  Initialized,  // first frame: defines the world frame
  Tracked,      // pose estimated against the current keyframe
  Lost          // estimation failed; pose is the last known one
};

struct TrackResult {
  TrackStatus status = TrackStatus::Lost;
  Pose T_world_cam = Pose::Identity();
  bool is_keyframe = false;
  int correspondences = 0;  // descriptor matches with valid keyframe depth
  int inliers = 0;

  // The keyframe this frame was tracked against (its frame id) and the pose
  // relative to it, so T_world_cam = T_world_ref * T_ref_cam. A backend that
  // corrects keyframe poses re-anchors frames with these. For the first frame
  // the reference is the frame itself.
  std::uint64_t reference_id = 0;
  Pose T_ref_cam = Pose::Identity();

  // Scale of this frame's depth relative to the keyframe's: the median, over
  // PnP inliers, of the keyframe point's depth seen from the current pose
  // divided by the current frame's own depth at the matched pixel. 0 when not
  // estimated (first frame, lost, or fewer than depth_scale_min_samples).
  double depth_scale_estimate = 0.0;
  // Factor to multiply this frame's depth by wherever it is used downstream
  // (backend, map): estimate^OdometryParams::depth_scale_alignment, using the
  // last valid estimate if this frame has none; 1 when alignment is off. A
  // keyframe's stored depth already carries it.
  double depth_scale = 1.0;

  // ICP against the keyframe, when OdometryParams::icp_mode ran it: the
  // fraction of this frame's points with a match and their RMS distance
  // (IcpResult). icp_accepted: the pose is ICP's (Refine keeps PnP's otherwise).
  double icp_fitness = 0.0;
  double icp_rmse_m = 0.0;
  bool icp_accepted = false;

  // PnP inliers as (keyframe pixel, current pixel), if OdometryParams::record_matches.
  std::vector<std::pair<cv::Point2f, cv::Point2f>> inlier_matches;
};

/// Keyframe-based RGB-D visual odometry. Keypoints of the current keyframe are
/// lifted to 3D with its depth image; each new frame's pose is the PnP solution
/// against those points. Tracking against a keyframe instead of the previous
/// frame stops small per-frame errors from accumulating while the camera
/// moves slowly. On failure the keyframe is kept and the next frame retries.
/// OdometryParams::icp_mode adds or substitutes ICP on the depth images.
class RgbdOdometry {
 public:
  /// `matcher` (not owned, must outlive the odometry) replaces the default
  /// ratio test (OdometryParams::match_ratio), e.g. with LightGlue.
  explicit RgbdOdometry(const CameraIntrinsics& camera, const OdometryParams& params = {},
                        FeatureMatcher* matcher = nullptr);

  TrackResult track(const RgbdFrame& frame, const Features& features);

 private:
  struct Keyframe {
    std::uint64_t id;
    Features features;
    std::vector<cv::Point2f> points;  // keypoint positions, for the matcher
    cv::Mat depth;
    Pose T_world_cam;
    std::shared_ptr<const IcpTarget> icp_target;  // null without ICP or without valid depth
  };

  bool needsNewKeyframe(const Pose& T_kf_cur, bool weak_match) const;
  Keyframe makeKeyframe(const RgbdFrame& frame, const Features& features, const Pose& T_world_cam,
                        double depth_scale) const;
  double appliedDepthScale() const;
  std::vector<Eigen::Vector3f> icpPoints(const cv::Mat& depth, double depth_scale) const;
  TrackResult trackIcpOnly(const RgbdFrame& frame, const Features& features, TrackResult result);

  CameraIntrinsics camera_;
  OdometryParams params_;
  FeatureMatcher* matcher_;
  std::optional<Keyframe> keyframe_;
  Pose last_pose_ = Pose::Identity();
  Pose previous_pose_ = Pose::Identity();  // the pose before last_pose_, for IcpMode::Only
  double last_depth_scale_ = 1.0;  // last valid estimate, the fallback when aligning
  // Undistorted normalized coordinates of the ICP sampling grid (row-major,
  // every icp_stride pixels), computed for the first depth image's size.
  mutable std::vector<cv::Point2f> icp_rays_;
  mutable cv::Size icp_grid_image_size_;
};

}  // namespace neuroslam
