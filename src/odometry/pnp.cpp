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
  const double max_error_px = 3.0 * params.reprojection_error_px;
  std::vector<cv::Point3d> inlier_points;
  inlier_points.reserve(result.inliers.size());
  for (const int i : result.inliers) inlier_points.push_back(object[i]);
  std::vector<cv::Point2d> projected;
  cv::projectPoints(inlier_points, rvec, tvec, cam.K(), cam.dist, projected);
  const cv::Vec3d t(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
  int consistent = 0;
  for (std::size_t k = 0; k < inlier_points.size(); ++k) {
    const cv::Vec3d p = R * cv::Vec3d(inlier_points[k]) + t;
    const cv::Point2d error = projected[k] - image[result.inliers[k]];
    if (p[2] > 0.0 && std::hypot(error.x, error.y) <= max_error_px) ++consistent;
  }
  if (consistent < params.min_inliers) return std::nullopt;
  Eigen::Matrix3d R_eigen;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) R_eigen(r, c) = R(r, c);

  result.T_cur_ref = Pose::Identity();
  result.T_cur_ref.linear() = R_eigen;
  result.T_cur_ref.translation() = Eigen::Vector3d(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
  return result;
}

}  // namespace neuroslam
