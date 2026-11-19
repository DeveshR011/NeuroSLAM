#pragma once

#include <filesystem>

#include <opencv2/core.hpp>

#include "core/camera.hpp"

namespace neuroslam {

struct CameraCalibration {
  CameraIntrinsics intrinsics;
  cv::Size image_size;
};

/// Reads a camera calibration in OpenCV's format, as written by
/// cv::calibrateCamera tools: image_width, image_height, camera_matrix (3x3)
/// and distortion_coefficients (k1 k2 p1 p2 [k3]). YAML, XML or JSON.
/// Throws std::runtime_error if the file is missing or malformed.
CameraCalibration loadCameraCalibration(const std::filesystem::path& file);

}  // namespace neuroslam
