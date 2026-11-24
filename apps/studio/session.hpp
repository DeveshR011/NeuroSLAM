#pragma once

// The engine behind the studio: builds the perception models, odometry and
// backend for one run, drives runPipeline on a worker thread and publishes the
// latest frame, map and telemetry for the GUI to poll. No Qt in here.

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "core/pose.hpp"
#include "inference/onnx_model.hpp"
#include "mapping/point_cloud.hpp"
#include "odometry/rgbd_odometry.hpp"
#include "runtime/pipeline.hpp"

namespace neuroslam::studio {

struct SessionConfig {
  bool live = false;                 // false: TUM dataset replay, true: webcam
  std::filesystem::path dataset;     // TUM sequence directory
  int camera_index = 0;
  std::filesystem::path calibration;  // OpenCV YAML, required for the webcam
  std::string features = "orb";      // orb | superpoint | disk
  std::string matcher = "ratio";     // ratio | lightglue (SuperPoint only), for tracking and the backend
  std::string depth = "sensor";      // sensor | neural (the webcam needs neural)
  std::string depth_model = "da2-s";  // neural depth: a metric model of depthModels()
  Device device = Device::DirectML;
  std::filesystem::path models = "models";
  bool slam = true;                  // local BA backend
  bool loops = true;                 // loop closure (needs models/vocab_<features>.bin)
  int ba_window = 8;
  double depth_edge = 0.0;
  double depth_align = 0.0;          // OdometryParams::depth_scale_alignment (for neural depth), 0 = off
  bool every_frame = true;           // true: no frame is dropped (same result as neuroslam_vo)
  bool pacing = true;                // replay at `fps`; false = as fast as frames load
  double fps = 30.0;
  double duration_s = 0.0;           // stop after this much stream time; 0 = whole sequence / until stopped
};

enum class SessionState { Idle, Loading, Running, Paused, Finished, Failed };
const char* stateName(SessionState state);

/// Last N samples of one stage, in milliseconds.
class RollingSeries {
 public:
  static constexpr std::size_t kCapacity = 300;
  void add(double ms);
  std::vector<double> values() const;  // oldest first
  double mean() const;
  double percentile(double p) const;

 private:
  std::array<double, kCapacity> data_{};
  std::size_t next_ = 0;
  std::size_t size_ = 0;
};

struct Telemetry {
  std::size_t captured = 0, dropped = 0, tracked = 0;
  std::size_t keyframes = 0, loops = 0, lost = 0;
  RollingSeries capture_ms, perceive_ms, track_ms, keyframe_ms, end_to_end_ms;
};

/// The newest tracked frame, for the image panels. The images are shared,
/// never written after publication.
struct FrameView {
  std::uint64_t seq = 0;  // 0 = nothing yet; increases with every published frame
  std::uint64_t id = 0;
  cv::Mat color, depth;   // BGR, CV_32F metres
  std::vector<cv::Point2f> keypoints;
  cv::Mat reference_gray;  // the keyframe this frame was tracked against
  std::vector<std::pair<cv::Point2f, cv::Point2f>> matches;  // (keyframe px, current px)
  TrackStatus status = TrackStatus::Lost;
  int inliers = 0;
  Pose T_world_cam = Pose::Identity();  // backend-corrected when the backend runs
};

/// Map state for the 3D view. Clouds are in their keyframe's camera frame and
/// only ever appended; poses are replaced as the backend refines them.
struct MapState {
  std::size_t clouds_total = 0;  // number of clouds published so far
  std::vector<std::pair<std::uint64_t, PointCloud>> new_clouds;  // clouds with index >= the caller's count
  std::unordered_map<std::uint64_t, Pose> keyframe_poses;
  std::vector<Eigen::Vector3f> trajectory;   // every tracked frame, corrected
  std::vector<std::pair<std::uint64_t, std::uint64_t>> loop_edges;
  std::vector<Eigen::Vector3f> groundtruth;  // first frame aligned to the estimate's origin
};

struct AccuracyResult {
  double ate_rmse_m = 0.0, ate_max_m = 0.0;
  double ate_sim3_m = 0.0, sim3_scale = 1.0;
  double rpe_trans_m = 0.0, rpe_rot_deg = 0.0;
  std::size_t pairs = 0;
};

struct RunResult {
  std::size_t frames = 0, captured = 0, dropped = 0, lost = 0, keyframes = 0, loops = 0;
  double wall_s = 0.0, stream_s = 0.0;
  double end_to_end_p50_ms = 0.0, end_to_end_p95_ms = 0.0;
  std::optional<AccuracyResult> odometry;  // ground truth only
  std::optional<AccuracyResult> final;     // with backend; == odometry without it
  Trajectory trajectory;                   // final, TUM convention
};

struct MapExport {
  std::size_t raw = 0, voxelized = 0, filtered = 0;
};

class Session {
 public:
  Session();
  ~Session();  // stops and joins
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /// Starts a run on the worker thread. Throws std::logic_error if one is active.
  void start(const SessionConfig& config);
  void setPaused(bool paused);
  void stop();  // asks the source to end; the pipeline drains and the run finishes

  SessionState state() const { return state_; }
  std::string message() const;  // status or error text
  SessionConfig config() const;

  FrameView frame() const;
  /// Map changes since the caller had `clouds_seen` clouds.
  MapState map(std::size_t clouds_seen) const;
  Telemetry telemetry() const;
  std::optional<RunResult> result() const;

  /// Voxel grid (+ optional statistical outlier removal) of the keyframe clouds,
  /// placed with the final keyframe poses, written as .ply or .pcd. Only after a run.
  MapExport exportMap(const std::filesystem::path& path, double voxel_m, bool remove_outliers) const;

 private:
  struct Run;
  void work(SessionConfig config);
  void publishFrame(const RgbdFrame& frame, const Features& features, TrackResult& result);
  void publishKeyframe(std::uint64_t id, PointCloud cloud_cam);

  std::atomic<SessionState> state_{SessionState::Idle};
  std::thread worker_;

  mutable std::mutex control_mutex_;
  std::condition_variable control_cv_;
  bool paused_ = false;
  bool resume_pending_ = false;
  bool stop_ = false;

  mutable std::mutex mutex_;  // everything below
  SessionConfig config_;
  std::string message_;
  FrameView frame_;
  cv::Mat reference_gray_;
  struct FrameRecord {
    std::uint64_t id, reference_id;
    Pose T_ref_cam, T_world_cam;
    bool is_keyframe;
  };
  std::vector<FrameRecord> frames_;
  std::vector<std::pair<std::uint64_t, PointCloud>> clouds_;
  std::unordered_map<std::uint64_t, Pose> keyframe_poses_;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> loop_edges_;
  std::vector<Eigen::Vector3f> groundtruth_;
  Telemetry telemetry_;
  PipelineCounters counters_;
  std::optional<RunResult> result_;
  std::unique_ptr<Run> run_;  // models, odometry, backend; kept after the run for export
};

}  // namespace neuroslam::studio
