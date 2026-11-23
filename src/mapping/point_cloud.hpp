#pragma once

#include <cstdint>
#include <iosfwd>
#include <vector>

#include <opencv2/core.hpp>

#include "core/camera.hpp"
#include "core/pose.hpp"

namespace neuroslam {

struct ColoredPoint {
  float x = 0.f, y = 0.f, z = 0.f;
  std::uint8_t r = 0, g = 0, b = 0;
};

using PointCloud = std::vector<ColoredPoint>;

/// Back-projects every `stride`-th pixel with depth in [min, max] into the
/// world frame, coloured from the BGR image. Distortion is handled as in
/// backProject(); depth must be registered to the colour image.
PointCloud cloudFromRgbd(const cv::Mat& color_bgr, const cv::Mat& depth_m, const CameraIntrinsics& camera,
                         const Pose& T_world_cam, int stride = 4, double min_depth_m = 0.1,
                         double max_depth_m = 4.0);

/// Maps every point through T (for example camera frame -> world frame).
PointCloud transformCloud(const PointCloud& cloud, const Pose& T);

/// Replaces the points in each occupied cubic voxel by their centroid with the
/// mean colour (the PCL VoxelGrid filter).
PointCloud voxelDownsample(const PointCloud& cloud, double voxel_size_m);

/// PCL-style statistical outlier removal: computes each point's mean distance
/// to its k nearest neighbours and drops points whose mean exceeds
/// mean + std_mul * stddev taken over the whole cloud.
PointCloud removeStatisticalOutliers(const PointCloud& cloud, int k = 16, double std_mul = 2.0);

/// PCL-style radius outlier removal: drops points with fewer than
/// `min_neighbors` other points within `radius_m`.
PointCloud removeRadiusOutliers(const PointCloud& cloud, double radius_m = 0.05, int min_neighbors = 8);

/// For each point of `query`, the distance (m) to its nearest point in
/// `reference` (kd-tree). Empty `reference` throws std::invalid_argument.
std::vector<float> nearestDistances(const PointCloud& query, const PointCloud& reference);

/// Binary little-endian PLY (x y z float, red green blue uchar). `out` must be
/// opened in binary mode.
void writePly(std::ostream& out, const PointCloud& cloud);

/// ASCII PCD v0.7 with fields x y z rgb (rgb packed as 0x00RRGGBB, type U).
void writePcd(std::ostream& out, const PointCloud& cloud);

}  // namespace neuroslam
