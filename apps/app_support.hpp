#pragma once

// Helpers shared by the command-line apps: printing, files, ground-truth checks.

#include <cstdint>
#include <filesystem>
#include <optional>
#include <unordered_map>
#include <vector>

#include <opencv2/core.hpp>

#include "backend/bow.hpp"
#include "backend/slam_backend.hpp"
#include "core/camera.hpp"
#include "core/latency.hpp"
#include "core/pose.hpp"
#include "mapping/point_cloud.hpp"

namespace neuroslam::app {

void printStage(const char* name, const LatencyStats& stats);

/// .pcd -> ASCII PCD, anything else -> binary PLY.
void writeMap(const std::filesystem::path& path, const PointCloud& cloud);

/// Throws with a hint to run neuroslam_vocab if the file is missing.
Vocabulary loadVocabulary(const std::filesystem::path& path);

/// groundtruth.txt of a TUM sequence, if present.
std::optional<Trajectory> loadGroundtruth(const std::filesystem::path& sequence_dir);

/// ATE (SE(3) and Sim(3) alignment) and RPE (1 s) under a label.
void printAccuracy(const char* label, const Trajectory& estimate, const Trajectory& groundtruth);

/// Compares each accepted loop closure's relative pose with ground truth, to
/// show whether any false loop got through.
void printLoopCheck(const std::vector<LoopClosure>& loops, const std::unordered_map<std::uint64_t, double>& timestamp_of,
                    const Trajectory& groundtruth);

/// Keyframe point clouds kept in their camera frame, so the map can be
/// assembled with the final (backend-corrected) keyframe poses.
class KeyframeClouds {
 public:
  void add(std::uint64_t id, const cv::Mat& color, const cv::Mat& depth, const CameraIntrinsics& camera,
           const Pose& T_world_odometry);
  /// World-frame map with the backend's keyframe poses, or the odometry poses
  /// when `backend` is null.
  PointCloud assemble(const SlamBackend* backend) const;
  std::size_t pointCount() const;

 private:
  struct Entry {
    std::uint64_t id;
    Pose T_world_odometry;
    PointCloud cloud_cam;
  };
  std::vector<Entry> entries_;
};

/// Voxel grid + statistical outlier removal + export, with a summary line.
void finishMap(const std::filesystem::path& path, const PointCloud& raw, double voxel_m);

}  // namespace neuroslam::app
