#include "odometry/rgbd_odometry.hpp"

#include <algorithm>
#include <limits>
#include <numbers>

namespace neuroslam {
namespace {

/// True if the 3x3 depth window around `pt` is hole-free and spans at most
/// `max_relative_range * z`, i.e. the keypoint is not on an occluding edge.
bool isDepthSmooth(const cv::Mat& depth, const cv::Point2f& pt, double z, double max_relative_range) {
  const int u = cvRound(pt.x);
  const int v = cvRound(pt.y);
  if (u < 1 || v < 1 || u >= depth.cols - 1 || v >= depth.rows - 1) return false;
  float lo = std::numeric_limits<float>::max(), hi = 0.f;
  for (int dv = -1; dv <= 1; ++dv) {
    for (int du = -1; du <= 1; ++du) {
      const float d = depth.at<float>(v + dv, u + du);
      if (!(d > 0.f)) return false;
      lo = std::min(lo, d);
      hi = std::max(hi, d);
    }
  }
  return hi - lo <= max_relative_range * z;
}

}  // namespace

RgbdOdometry::RgbdOdometry(const CameraIntrinsics& camera, const OdometryParams& params, FeatureMatcher* matcher)
    : camera_(camera), params_(params), matcher_(matcher) {}

RgbdOdometry::Keyframe RgbdOdometry::makeKeyframe(const RgbdFrame& frame, const Features& features,
                                                  const Pose& T_world_cam) const {
  return Keyframe{frame.id, features, matcher_ ? keypointPositions(features.keypoints) : std::vector<cv::Point2f>{},
                  frame.depth, T_world_cam};
}

bool RgbdOdometry::needsNewKeyframe(const Pose& T_kf_cur, int inliers) const {
  const double rotation_deg = rotationAngle(T_kf_cur) * 180.0 / std::numbers::pi;
  return T_kf_cur.translation().norm() >= params_.keyframe_translation_m ||
         rotation_deg >= params_.keyframe_rotation_deg || inliers < params_.keyframe_min_inliers;
}

TrackResult RgbdOdometry::track(const RgbdFrame& frame, const Features& features) {
  TrackResult result;
  if (!keyframe_) {
    keyframe_ = makeKeyframe(frame, features, Pose::Identity());
    last_pose_ = Pose::Identity();
    result.status = TrackStatus::Initialized;
    result.is_keyframe = true;
    result.reference_id = frame.id;
    return result;
  }
  result.reference_id = keyframe_->id;

  std::vector<cv::DMatch> matches;
  if (matcher_) {
    const std::vector<cv::Point2f> points = keypointPositions(features.keypoints);
    matches = matcher_->match({keyframe_->points, keyframe_->features.descriptors}, {points, features.descriptors});
  } else {
    matches = matchDescriptors(keyframe_->features.descriptors, features.descriptors, params_.match_ratio);
  }

  std::vector<cv::Point2f> kf_pixels, cur_pixels;
  std::vector<double> kf_depths;
  for (const auto& m : matches) {
    const cv::Point2f& kf_px = keyframe_->features.keypoints[m.queryIdx].pt;
    const double z = depthAt(keyframe_->depth, kf_px);
    if (z < params_.min_depth_m || z > params_.max_depth_m) continue;
    if (params_.depth_edge_threshold > 0.0 &&
        !isDepthSmooth(keyframe_->depth, kf_px, z, params_.depth_edge_threshold)) {
      continue;
    }
    kf_pixels.push_back(kf_px);
    kf_depths.push_back(z);
    cur_pixels.push_back(features.keypoints[m.trainIdx].pt);
  }
  result.correspondences = static_cast<int>(cur_pixels.size());

  const auto pnp = estimatePosePnp(backProject(camera_, kf_pixels, kf_depths), cur_pixels, camera_, params_.pnp);
  if (!pnp) {
    result.status = TrackStatus::Lost;
    result.T_world_cam = last_pose_;
    result.T_ref_cam = keyframe_->T_world_cam.inverse() * last_pose_;
    return result;
  }

  const Pose T_kf_cur = pnp->T_cur_ref.inverse();
  result.T_world_cam = keyframe_->T_world_cam * T_kf_cur;  // T_world_cur = T_world_kf * T_kf_cur
  result.T_ref_cam = T_kf_cur;
  result.inliers = static_cast<int>(pnp->inliers.size());
  result.status = TrackStatus::Tracked;
  last_pose_ = result.T_world_cam;
  if (params_.record_matches) {
    result.inlier_matches.reserve(pnp->inliers.size());
    for (const int i : pnp->inliers) result.inlier_matches.emplace_back(kf_pixels[i], cur_pixels[i]);
  }

  if (needsNewKeyframe(T_kf_cur, result.inliers)) {
    keyframe_ = makeKeyframe(frame, features, result.T_world_cam);
    result.is_keyframe = true;
  }
  return result;
}

}  // namespace neuroslam
