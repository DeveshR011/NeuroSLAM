#pragma once

// Helpers shared by the command-line apps: printing, files, ground-truth checks.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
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

/// Minimal JSON object writer for metrics files: numbers, strings, objects.
class JsonObject {
 public:
  JsonObject& add(const std::string& key, double value);  // NaN / inf -> null
  JsonObject& add(const std::string& key, const std::string& value);
  JsonObject& add(const std::string& key, const char* value) { return add(key, std::string(value)); }
  JsonObject& add(const std::string& key, const JsonObject& value);
  std::string str(int indent = 0) const;

 private:
  struct Entry {
    std::string key;
    std::string scalar;                         // serialized number or string
    std::shared_ptr<const JsonObject> object;   // or a nested object
  };
  std::vector<Entry> entries_;
};

/// {mean, p50, p95, max, n} of a stage.
JsonObject latencyJson(const LatencyStats& stats);

/// ATE (SE(3) and Sim(3)) and RPE (1 s) as printed by printAccuracy.
JsonObject accuracyJson(const Trajectory& estimate, const Trajectory& groundtruth);

/// Each accepted loop closure's relative pose compared with ground truth.
struct LoopCheck {
  std::size_t checked = 0;
  double trans_median_m = 0.0, trans_max_m = 0.0;
  double rot_median_deg = 0.0, rot_max_deg = 0.0;
  std::size_t over_10cm = 0;
};
std::optional<LoopCheck> checkLoops(const std::vector<LoopClosure>& loops,
                                    const std::unordered_map<std::uint64_t, double>& timestamp_of,
                                    const Trajectory& groundtruth);

/// Ground-truth pose nearest in time to `t`, if within `max_dt`.
std::optional<Pose> groundtruthPoseAt(const Trajectory& groundtruth, double t, double max_dt = 0.02);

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
