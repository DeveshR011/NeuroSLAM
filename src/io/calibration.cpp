#include "io/calibration.hpp"

#include <stdexcept>

namespace neuroslam {

CameraCalibration loadCameraCalibration(const std::filesystem::path& file) {
  cv::FileStorage fs(file.string(), cv::FileStorage::READ);
  if (!fs.isOpened()) throw std::runtime_error("cannot open calibration " + file.string());

  cv::Mat K, D;
  int width = 0, height = 0;
  fs["image_width"] >> width;
  fs["image_height"] >> height;
  fs["camera_matrix"] >> K;
  fs["distortion_coefficients"] >> D;
  if (width <= 0 || height <= 0 || K.rows != 3 || K.cols != 3) {
    throw std::runtime_error("calibration " + file.string() + " needs image_width, image_height and a 3x3 camera_matrix");
  }
  K.convertTo(K, CV_64F);

  CameraCalibration calib;
  calib.image_size = {width, height};
  calib.intrinsics.fx = K.at<double>(0, 0);
  calib.intrinsics.fy = K.at<double>(1, 1);
  calib.intrinsics.cx = K.at<double>(0, 2);
  calib.intrinsics.cy = K.at<double>(1, 2);
  if (!D.empty()) {
    D.convertTo(D, CV_64F);
    const cv::Mat d = D.reshape(1, 1);
    if (d.cols != 4 && d.cols != 5) throw std::runtime_error("calibration: expected 4 or 5 distortion coefficients");
    for (int i = 0; i < d.cols; ++i) calib.intrinsics.dist[i] = d.at<double>(i);
  }
  return calib;
}

}  // namespace neuroslam
