#include "odometry/rgbd_odometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>

#include <Eigen/Geometry>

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

/// The pose with its rotation projected back onto SO(3). Pose products drift
/// off it by rounding, and Isometry3d::inverse() transposes the rotation as if
/// they did not; the constant-velocity recursion (a pose times an inverse
/// times a pose, every frame) would otherwise roughly quadruple the drift
/// per frame until the "rotation" visibly scales the clouds.
Pose orthonormalized(const Pose& T) {
  Pose out = T;
  out.linear() = Eigen::Quaterniond(T.linear()).normalized().toRotationMatrix();
  return out;
}

}  // namespace

RgbdOdometry::RgbdOdometry(const CameraIntrinsics& camera, const OdometryParams& params, FeatureMatcher* matcher)
    : camera_(camera), params_(params), matcher_(matcher) {}

RgbdOdometry::Keyframe RgbdOdometry::makeKeyframe(const RgbdFrame& frame, const Features& features,
                                                  const Pose& T_world_cam, double depth_scale) const {
  Keyframe keyframe{frame.id, features,
                    matcher_ ? keypointPositions(features.keypoints) : std::vector<cv::Point2f>{},
                    depth_scale == 1.0 ? frame.depth : cv::Mat(frame.depth * depth_scale), T_world_cam, nullptr};
  if (params_.icp_mode != IcpMode::Off) {
    std::vector<Eigen::Vector3f> points = icpPoints(frame.depth, depth_scale);
    if (!points.empty()) keyframe.icp_target = std::make_shared<const IcpTarget>(std::move(points));
  }
  return keyframe;
}

std::vector<Eigen::Vector3f> RgbdOdometry::icpPoints(const cv::Mat& depth, double depth_scale) const {
  const int stride = std::max(1, params_.icp_stride);
  if (depth.size() != icp_grid_image_size_) {
    // Undistorting is the costly part of back-projection and the same for every frame.
    std::vector<cv::Point2f> pixels;
    for (int v = 0; v < depth.rows; v += stride) {
      for (int u = 0; u < depth.cols; u += stride) pixels.emplace_back(static_cast<float>(u), static_cast<float>(v));
    }
    icp_rays_.clear();
    for (const Eigen::Vector3d& p : backProject(camera_, pixels, std::vector<double>(pixels.size(), 1.0))) {
      icp_rays_.emplace_back(static_cast<float>(p.x()), static_cast<float>(p.y()));
    }
    icp_grid_image_size_ = depth.size();
  }
  PointCloud cloud;
  cloud.reserve(icp_rays_.size());
  std::size_t i = 0;
  for (int v = 0; v < depth.rows; v += stride) {
    for (int u = 0; u < depth.cols; u += stride, ++i) {
      const double z = depth.at<float>(v, u) * depth_scale;
      if (z < params_.min_depth_m || z > params_.max_depth_m) continue;
      const auto zf = static_cast<float>(z);
      cloud.push_back({icp_rays_[i].x * zf, icp_rays_[i].y * zf, zf});
    }
  }
  return cloudPoints(params_.icp_voxel_m > 0.0 ? voxelDownsample(cloud, params_.icp_voxel_m) : cloud);
}

double RgbdOdometry::appliedDepthScale() const {
  return params_.depth_scale_alignment > 0.0 ? std::pow(last_depth_scale_, params_.depth_scale_alignment) : 1.0;
}

bool RgbdOdometry::needsNewKeyframe(const Pose& T_kf_cur, bool weak_match) const {
  const double rotation_deg = rotationAngle(T_kf_cur) * 180.0 / std::numbers::pi;
  return T_kf_cur.translation().norm() >= params_.keyframe_translation_m ||
         rotation_deg >= params_.keyframe_rotation_deg || weak_match;
}

TrackResult RgbdOdometry::track(const RgbdFrame& frame, const Features& features) {
  TrackResult result;
  if (!keyframe_) {
    keyframe_ = makeKeyframe(frame, features, Pose::Identity(), 1.0);  // defines the map's depth scale
    last_pose_ = Pose::Identity();
    previous_pose_ = Pose::Identity();
    last_depth_scale_ = 1.0;
    result.status = TrackStatus::Initialized;
    result.is_keyframe = true;
    result.reference_id = frame.id;
    return result;
  }
  result.reference_id = keyframe_->id;
  if (params_.icp_mode == IcpMode::Only) return trackIcpOnly(frame, features, std::move(result));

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

  const std::vector<Eigen::Vector3d> kf_points = backProject(camera_, kf_pixels, kf_depths);
  const auto pnp = estimatePosePnp(kf_points, cur_pixels, camera_, params_.pnp);
  if (!pnp) {
    result.depth_scale = appliedDepthScale();
    result.status = TrackStatus::Lost;
    result.T_world_cam = last_pose_;
    result.T_ref_cam = keyframe_->T_world_cam.inverse() * last_pose_;
    return result;
  }

  Pose T_kf_cur = pnp->T_cur_ref.inverse();
  result.T_world_cam = keyframe_->T_world_cam * T_kf_cur;  // T_world_cur = T_world_kf * T_kf_cur
  result.T_ref_cam = T_kf_cur;
  result.inliers = static_cast<int>(pnp->inliers.size());
  result.status = TrackStatus::Tracked;
  last_pose_ = result.T_world_cam;
  if (params_.record_matches) {
    result.inlier_matches.reserve(pnp->inliers.size());
    for (const int i : pnp->inliers) result.inlier_matches.emplace_back(kf_pixels[i], cur_pixels[i]);
  }

  // Depth scale against the keyframe: where the keyframe says each inlier is,
  // over where this frame's own depth says it is.
  std::vector<double> ratios;
  ratios.reserve(pnp->inliers.size());
  for (const int i : pnp->inliers) {
    const double z_kf = (pnp->T_cur_ref * kf_points[i]).z();
    const double z_cur = depthAt(frame.depth, cur_pixels[i]);
    if (z_cur < params_.min_depth_m || z_cur > params_.max_depth_m || z_kf <= 0.0) continue;
    ratios.push_back(z_kf / z_cur);
  }
  if (!ratios.empty() && static_cast<int>(ratios.size()) >= params_.depth_scale_min_samples) {
    const auto mid = ratios.begin() + static_cast<std::ptrdiff_t>(ratios.size() / 2);
    std::nth_element(ratios.begin(), mid, ratios.end());
    result.depth_scale_estimate = *mid;
    // Every keyframe is at the map's scale when aligning, so an estimate
    // against any of them is a fallback for a later frame without one.
    last_depth_scale_ = result.depth_scale_estimate;
  }
  result.depth_scale = appliedDepthScale();

  if (params_.icp_mode == IcpMode::Refine && keyframe_->icp_target) {
    const IcpResult icp =
        keyframe_->icp_target->align(icpPoints(frame.depth, result.depth_scale), T_kf_cur, params_.icp);
    result.icp_fitness = icp.fitness;
    result.icp_rmse_m = icp.rmse_m;
    if (icp.fitness >= params_.icp_min_fitness) {
      T_kf_cur = icp.T_target_source;
      result.T_world_cam = keyframe_->T_world_cam * T_kf_cur;
      result.T_ref_cam = T_kf_cur;
      result.icp_accepted = true;
      last_pose_ = result.T_world_cam;
    }
  }

  if (needsNewKeyframe(T_kf_cur, result.inliers < params_.keyframe_min_inliers)) {
    keyframe_ = makeKeyframe(frame, features, result.T_world_cam, result.depth_scale);
    result.is_keyframe = true;
  }
  return result;
}

TrackResult RgbdOdometry::trackIcpOnly(const RgbdFrame& frame, const Features& features, TrackResult result) {
  result.depth_scale = appliedDepthScale();
  // Constant velocity: the last frame-to-frame motion again.
  const Pose guess = orthonormalized(last_pose_ * (previous_pose_.inverse() * last_pose_));
  IcpResult icp;
  if (keyframe_->icp_target) {
    icp = keyframe_->icp_target->align(icpPoints(frame.depth, result.depth_scale),
                                       keyframe_->T_world_cam.inverse() * guess, params_.icp);
  }
  result.correspondences = static_cast<int>(icp.correspondences);
  result.icp_fitness = icp.fitness;
  result.icp_rmse_m = icp.rmse_m;
  if (icp.fitness < params_.icp_min_fitness) {
    result.status = TrackStatus::Lost;
    result.T_world_cam = last_pose_;
    result.T_ref_cam = keyframe_->T_world_cam.inverse() * last_pose_;
    previous_pose_ = last_pose_;  // no motion model to trust after a loss
    return result;
  }
  const Pose T_kf_cur = icp.T_target_source;
  result.T_world_cam = orthonormalized(keyframe_->T_world_cam * T_kf_cur);
  result.T_ref_cam = T_kf_cur;
  result.status = TrackStatus::Tracked;
  result.icp_accepted = true;
  previous_pose_ = last_pose_;
  last_pose_ = result.T_world_cam;
  if (needsNewKeyframe(T_kf_cur, icp.fitness < params_.icp_keyframe_fitness)) {
    keyframe_ = makeKeyframe(frame, features, result.T_world_cam, result.depth_scale);
    result.is_keyframe = true;
  }
  return result;
}

}  // namespace neuroslam
