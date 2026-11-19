#include "odometry/pnp.hpp"

#include <algorithm>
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
  Eigen::Matrix3d R_eigen;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) R_eigen(r, c) = R(r, c);

  result.T_cur_ref = Pose::Identity();
  result.T_cur_ref.linear() = R_eigen;
  result.T_cur_ref.translation() = Eigen::Vector3d(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
  return result;
}

}  // namespace neuroslam
