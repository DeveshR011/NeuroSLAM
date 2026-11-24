#include "odometry/pnp.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <opencv2/calib3d.hpp>

namespace neuroslam {

std::optional<PnpResult> estimatePosePnp(const std::vector<Eigen::Vector3d>& points_ref,
                                         const std::vector<cv::Point2f>& pixels_cur,
                                         const CameraIntrinsics& cam, const PnpParams& params) {
  if (points_ref.size() != pixels_cur.size()) {
    throw std::invalid_argument("estimatePosePnp: points and pixels differ in size");
  }
  if (static_cast<int>(points_ref.size()) < std::max(params.min_inliers, 6)) return std::nullopt;

  std::vector<cv::Point3d> object;
  object.reserve(points_ref.size());
  for (const auto& p : points_ref) object.emplace_back(p.x(), p.y(), p.z());
  std::vector<cv::Point2d> image(pixels_cur.begin(), pixels_cur.end());

  cv::Mat rvec, tvec;
  PnpResult result;
  const bool ok = cv::solvePnPRansac(object, image, cam.K(), cam.dist, rvec, tvec, false, params.iterations,
                                     params.reprojection_error_px, params.confidence, result.inliers);
  if (!ok || static_cast<int>(result.inliers.size()) < params.min_inliers) return std::nullopt;

  // solvePnP returns the transform that maps object points into the camera: x_cur = R x_ref + t.
  cv::Matx33d R;
  cv::Rodrigues(rvec, R);

  // OpenCV refines the RANSAC pose on all its inliers, and on degenerate
  // geometry (nearly flat network depth) that refinement can run away: a live
  // webcam run once got a pose 4e12 m from its keyframe. Keep the result only
  // if enough inliers are still in front of the camera and near their
  // observations under the final pose. The bound is looser than RANSAC's:
  // the refinement legitimately moves marginal inliers a little past it,
  // while a runaway pose misses by orders of magnitude.
  Eigen::Matrix3d R_eigen;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) R_eigen(r, c) = R(r, c);
  result.T_cur_ref = Pose::Identity();
  result.T_cur_ref.linear() = R_eigen;
  result.T_cur_ref.translation() = Eigen::Vector3d(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
  if (countConsistentInliers(points_ref, pixels_cur, result.inliers, result.T_cur_ref, cam,
                             3.0 * params.reprojection_error_px) < params.min_inliers)
    return std::nullopt;
  return result;
}

int countConsistentInliers(const std::vector<Eigen::Vector3d>& points_ref, const std::vector<cv::Point2f>& pixels_cur,
                           const std::vector<int>& inliers, const Pose& T_cur_ref, const CameraIntrinsics& cam,
                           double max_error_px) {
  if (inliers.empty()) return 0;
  cv::Matx33d R;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) R(r, c) = T_cur_ref.linear()(r, c);
  const Eigen::Vector3d& translation = T_cur_ref.translation();
  const cv::Vec3d t(translation.x(), translation.y(), translation.z());
  cv::Vec3d rvec;
  cv::Rodrigues(R, rvec);
  std::vector<cv::Point3d> points;
  points.reserve(inliers.size());
  for (const int i : inliers) points.emplace_back(points_ref[i].x(), points_ref[i].y(), points_ref[i].z());
  std::vector<cv::Point2d> projected;
  cv::projectPoints(points, rvec, t, cam.K(), cam.dist, projected);
  int consistent = 0;
  for (std::size_t k = 0; k < points.size(); ++k) {
    // The projection divides by the depth, so a point behind the camera can
    // still land on its pixel; the depth has to be checked separately.
    const cv::Vec3d p = R * cv::Vec3d(points[k]) + t;
    const cv::Point2f& seen = pixels_cur[inliers[k]];
    if (p[2] > 0.0 && std::hypot(projected[k].x - seen.x, projected[k].y - seen.y) <= max_error_px) ++consistent;
  }
  return consistent;
}

}  // namespace neuroslam
