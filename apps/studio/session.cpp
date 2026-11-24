#include "session.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>

#include "app_support.hpp"
#include "backend/slam_backend.hpp"
#include "depth/neural_depth.hpp"
#include "eval/metrics.hpp"
#include "features/matcher.hpp"
#include "features/orb.hpp"
#include "features/disk.hpp"
#include "features/superpoint.hpp"
#include "io/calibration.hpp"
#include "io/tum_dataset.hpp"
#include "runtime/frame_sources.hpp"

namespace neuroslam::studio {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int kMaxFeatures = 1000;  // as in the command-line apps
constexpr int kDisplayCloudStride = 8;

std::int64_t nowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

std::optional<AccuracyResult> accuracy(const Trajectory& estimate, const Trajectory& groundtruth,
                                       Pose* T_gt_est = nullptr) {
  try {
    const AteResult ate = computeAte(estimate, groundtruth);
    const AteResult sim3 = computeAte(estimate, groundtruth, 0.02, /*align_scale=*/true);
    const RpeResult rpe = computeRpe(estimate, groundtruth);
    if (T_gt_est) *T_gt_est = ate.T_gt_est;
    return AccuracyResult{ate.rmse_m, ate.max_m, sim3.rmse_m, sim3.scale, rpe.trans_rmse_m, rpe.rot_rmse_deg, ate.pairs};
  } catch (const std::exception&) {
    return std::nullopt;  // too few poses (a run stopped early)
  }
}

/// Ground-truth pose nearest in time to `t`.
const StampedPose* nearestPose(const Trajectory& trajectory, double t) {
  const auto it = std::lower_bound(trajectory.begin(), trajectory.end(), t,
                                   [](const StampedPose& p, double v) { return p.timestamp < v; });
  const StampedPose* best = it != trajectory.end() ? &*it : nullptr;
  if (it != trajectory.begin() && (!best || t - std::prev(it)->timestamp < best->timestamp - t)) {
    best = &*std::prev(it);
  }
  return best;
}

std::vector<Eigen::Vector3f> transformedPositions(const Trajectory& trajectory, const Pose& T) {
  std::vector<Eigen::Vector3f> out;
  out.reserve(trajectory.size());
  for (const StampedPose& p : trajectory) out.push_back((T * p.T_world_cam.translation()).cast<float>());
  return out;
}

}  // namespace

const char* stateName(SessionState state) {
  switch (state) {
    case SessionState::Idle: return "Idle";
    case SessionState::Loading: return "Loading";
    case SessionState::Running: return "Running";
    case SessionState::Paused: return "Paused";
    case SessionState::Finished: return "Finished";
    case SessionState::Failed: return "Failed";
  }
  return "?";
}

void RollingSeries::add(double ms) {
  data_[next_] = ms;
  next_ = (next_ + 1) % kCapacity;
  size_ = std::min(size_ + 1, kCapacity);
}

std::vector<double> RollingSeries::values() const {
  std::vector<double> out;
  out.reserve(size_);
  const std::size_t first = (next_ + kCapacity - size_) % kCapacity;
  for (std::size_t i = 0; i < size_; ++i) out.push_back(data_[(first + i) % kCapacity]);
  return out;
}

double RollingSeries::mean() const {
  if (size_ == 0) return 0.0;
  double sum = 0.0;
  for (std::size_t i = 0; i < size_; ++i) sum += data_[i];
  return sum / static_cast<double>(size_);
}

double RollingSeries::percentile(double p) const {
  std::vector<double> v = values();
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const auto rank = static_cast<std::size_t>(std::ceil(p / 100.0 * static_cast<double>(v.size())));
  return v[std::clamp<std::size_t>(rank, 1, v.size()) - 1];
}

/// Everything one run owns. Built on the worker thread, kept afterwards so the
/// map can be exported with the final keyframe poses.
struct Session::Run {
  CameraIntrinsics camera;
  cv::Size image_size;
  std::optional<TumReplaySource> replay;
  std::optional<CameraSource> camera_source;
  std::optional<OrbExtractor> orb;
  std::optional<SuperPointExtractor> superpoint;
  std::optional<DiskExtractor> disk;
  std::optional<NeuralDepth> depth_net;
  // One LightGlue session per thread: tracking and the keyframe stage run concurrently.
  std::optional<LightGlueMatcher> track_lightglue, backend_lightglue;
  std::optional<RgbdOdometry> odometry;
  std::optional<Vocabulary> vocabulary;
  std::optional<SlamBackend> backend;
  app::KeyframeClouds clouds;  // stride 4, as neuroslam_run --map
  std::vector<std::uint64_t> keyframe_ids;
  std::array<std::atomic<std::int64_t>, 64> capture_ns{};  // by frame id % 64
};

Session::Session() = default;

Session::~Session() {
  stop();
  if (worker_.joinable()) worker_.join();
}

void Session::start(const SessionConfig& config) {
  const SessionState s = state_;
  if (s == SessionState::Loading || s == SessionState::Running || s == SessionState::Paused) {
    throw std::logic_error("a run is already active");
  }
  if (worker_.joinable()) worker_.join();
  {
    std::lock_guard lock(control_mutex_);
    paused_ = resume_pending_ = stop_ = false;
  }
  {
    std::lock_guard lock(mutex_);
    config_ = config;
    message_ = "Loading models";
    frame_ = {};
    reference_gray_.release();
    frames_.clear();
    clouds_.clear();
    keyframe_poses_.clear();
    loop_edges_.clear();
    groundtruth_.clear();
    telemetry_ = {};
    counters_.captured = counters_.dropped = counters_.tracked = 0;
    result_.reset();
    run_.reset();
  }
  state_ = SessionState::Loading;
  worker_ = std::thread([this, config] { work(config); });
}

void Session::setPaused(bool paused) {
  {
    std::lock_guard lock(control_mutex_);
    if (paused_ == paused) return;
    paused_ = paused;
    if (!paused) resume_pending_ = true;
  }
  control_cv_.notify_all();
  SessionState expected = paused ? SessionState::Running : SessionState::Paused;
  state_.compare_exchange_strong(expected, paused ? SessionState::Paused : SessionState::Running);
}

void Session::stop() {
  {
    std::lock_guard lock(control_mutex_);
    stop_ = true;
  }
  control_cv_.notify_all();
}

std::string Session::message() const {
  std::lock_guard lock(mutex_);
  return message_;
}

SessionConfig Session::config() const {
  std::lock_guard lock(mutex_);
  return config_;
}

FrameView Session::frame() const {
  std::lock_guard lock(mutex_);
  return frame_;
}

MapState Session::map(std::size_t clouds_seen) const {
  std::lock_guard lock(mutex_);
  MapState view;
  view.clouds_total = clouds_.size();
  for (std::size_t i = clouds_seen; i < clouds_.size(); ++i) view.new_clouds.push_back(clouds_[i]);
  view.keyframe_poses = keyframe_poses_;
  view.trajectory.reserve(frames_.size());
  for (const FrameRecord& f : frames_) {
    Pose pose = f.T_world_cam;
    if (f.is_keyframe) {
      if (const auto it = keyframe_poses_.find(f.id); it != keyframe_poses_.end()) pose = it->second;
    } else if (const auto it = keyframe_poses_.find(f.reference_id); it != keyframe_poses_.end()) {
      pose = it->second * f.T_ref_cam;
    }
    view.trajectory.push_back(pose.translation().cast<float>());
  }
  view.loop_edges = loop_edges_;
  view.groundtruth = groundtruth_;
  return view;
}

Telemetry Session::telemetry() const {
  std::lock_guard lock(mutex_);
  Telemetry t = telemetry_;
  t.captured = counters_.captured;
  t.dropped = counters_.dropped;
  t.tracked = counters_.tracked;
  return t;
}

std::optional<RunResult> Session::result() const {
  std::lock_guard lock(mutex_);
  return result_;
}

void Session::publishFrame(const RgbdFrame& frame, const Features& features, TrackResult& result) {
  FrameView view;
  view.id = frame.id;
  view.color = frame.color;
  view.depth = frame.depth;
  view.keypoints.reserve(features.keypoints.size());
  for (const cv::KeyPoint& k : features.keypoints) view.keypoints.push_back(k.pt);
  view.matches = std::move(result.inlier_matches);
  result.inlier_matches = {};  // not kept in the pipeline report
  view.status = result.status;
  view.inliers = result.inliers;

  std::lock_guard lock(mutex_);
  view.seq = frame_.seq + 1;
  view.reference_gray = reference_gray_;
  view.T_world_cam = result.T_world_cam;
  if (const auto it = keyframe_poses_.find(result.reference_id); it != keyframe_poses_.end()) {
    view.T_world_cam = it->second * result.T_ref_cam;
  }
  frames_.push_back({frame.id, result.reference_id, result.T_ref_cam, result.T_world_cam, result.is_keyframe});
  if (result.is_keyframe) reference_gray_ = frame.gray;
  if (result.status == TrackStatus::Lost) ++telemetry_.lost;
  frame_ = std::move(view);
}

void Session::work(SessionConfig cfg) {
  try {
    auto run = std::make_unique<Run>();
    std::optional<Trajectory> groundtruth;
    double first_timestamp = 0.0;

    // Source.
    if (cfg.live) {
      if (cfg.calibration.empty()) throw std::runtime_error("the webcam needs a calibration file");
      if (cfg.depth != "neural") throw std::runtime_error("the webcam has no depth: choose neural depth");
      const CameraCalibration calibration = loadCameraCalibration(cfg.calibration);
      run->camera = calibration.intrinsics;
      run->image_size = calibration.image_size;
      CameraOptions options;
      options.index = cfg.camera_index;
      options.size = calibration.image_size;
      options.fps = cfg.fps;
      options.duration_s = cfg.duration_s > 0.0 ? cfg.duration_s : 1e9;  // 0: until stopped
      run->camera_source.emplace(options);
    } else {
      TumSequence sequence = openTumSequence(cfg.dataset);
      if (sequence.frames.empty()) throw std::runtime_error("the sequence has no frames");
      run->camera = sequence.camera;
      run->image_size = loadFrame(sequence, 0).color.size();
      first_timestamp = sequence.frames.front().timestamp;
      ReplayOptions options;
      options.fps = cfg.fps;
      options.realtime = cfg.pacing;
      options.duration_s = cfg.duration_s;
      run->replay.emplace(std::move(sequence), options);
      groundtruth = app::loadGroundtruth(cfg.dataset);
    }

    // Perception, odometry, backend.
    if (cfg.features == "orb") {
      run->orb.emplace(kMaxFeatures);
    } else if (cfg.features == "superpoint") {
      run->superpoint.emplace(cfg.models / "superpoint.onnx", cfg.device, run->image_size, kMaxFeatures);
    } else if (cfg.features == "disk") {
      run->disk.emplace(cfg.models / "disk.onnx", cfg.device, run->image_size, kMaxFeatures);
    } else {
      throw std::runtime_error("unknown features " + cfg.features);
    }
    if (cfg.depth == "neural") {
      const DepthModelSpec& spec = depthModel(cfg.depth_model);
      if (spec.output != DepthOutput::MetricDepth) {
        throw std::runtime_error(cfg.depth_model + " predicts relative depth: choose a metric model");
      }
      run->depth_net.emplace(cfg.models, spec, cfg.device, run->image_size);
    }
    if (cfg.matcher == "lightglue") {
      if (!run->superpoint) throw std::runtime_error("LightGlue matches SuperPoint features: choose SuperPoint");
      run->track_lightglue.emplace(cfg.models / kLightGlueModelFile, cfg.device, run->image_size, 0.0f, kMaxFeatures);
      if (cfg.slam) {
        run->backend_lightglue.emplace(cfg.models / kLightGlueModelFile, cfg.device, run->image_size, 0.0f,
                                       kMaxFeatures);
      }
    } else if (cfg.matcher != "ratio") {
      throw std::runtime_error("unknown matcher " + cfg.matcher);
    }
    OdometryParams odometry_params;
    odometry_params.depth_edge_threshold = cfg.depth_edge;
    odometry_params.depth_scale_alignment = cfg.depth_align;
    odometry_params.record_matches = true;
    run->odometry.emplace(run->camera, odometry_params, run->track_lightglue ? &*run->track_lightglue : nullptr);
    if (cfg.slam) {
      if (cfg.loops) run->vocabulary = app::loadVocabulary(cfg.models / ("vocab_" + cfg.features + ".bin"));
      BackendParams params;
      params.ba_window = cfg.ba_window;
      params.loop_closure = cfg.loops;
      run->backend.emplace(run->camera, run->vocabulary ? &*run->vocabulary : nullptr, params,
                           run->backend_lightglue ? &*run->backend_lightglue : nullptr);
    }

    {
      std::lock_guard lock(mutex_);
      if (groundtruth && !groundtruth->empty()) {
        // Until the run ends, anchor ground truth at the first frame (the estimate's origin).
        if (const StampedPose* first = nearestPose(*groundtruth, first_timestamp)) {
          groundtruth_ = transformedPositions(*groundtruth, first->T_world_cam.inverse());
        }
      }
      message_ = "Running";
    }
    {
      std::lock_guard lock(control_mutex_);
      if (stop_) throw std::runtime_error("stopped before the run started");
      state_ = paused_ ? SessionState::Paused : SessionState::Running;
    }

    Run& r = *run;
    {
      std::lock_guard lock(mutex_);
      run_ = std::move(run);
    }

    PipelineStages stages;
    stages.capture = [&]() -> std::optional<RgbdFrame> {
      {
        std::unique_lock lock(control_mutex_);
        control_cv_.wait(lock, [&] { return !paused_ || stop_; });
        if (stop_) return std::nullopt;
        if (resume_pending_) {
          resume_pending_ = false;
          if (r.replay) r.replay->restartPacing();
        }
      }
      const Stopwatch t;
      std::optional<RgbdFrame> frame = r.replay ? r.replay->next() : r.camera_source->next();
      if (frame) {
        r.capture_ns[frame->id % r.capture_ns.size()] = nowNs();
        std::lock_guard lock(mutex_);
        telemetry_.capture_ms.add(t.elapsedMs());
      }
      return frame;
    };
    stages.perceive = [&](RgbdFrame& frame) {
      const Stopwatch t;
      if (r.depth_net) frame.depth = r.depth_net->predict(frame.color);
      Features features = r.orb          ? r.orb->extract(frame.gray)
                          : r.superpoint ? r.superpoint->extract(frame.gray)
                                         : r.disk->extract(frame.color);
      std::lock_guard lock(mutex_);
      telemetry_.perceive_ms.add(t.elapsedMs());
      return features;
    };
    stages.track = [&](const RgbdFrame& frame, const Features& features) {
      const Stopwatch t;
      TrackResult result = r.odometry->track(frame, features);
      const double track_ms = t.elapsedMs();
      publishFrame(frame, features, result);
      const double end_to_end_ms = (nowNs() - r.capture_ns[frame.id % r.capture_ns.size()]) / 1e6;
      std::lock_guard lock(mutex_);
      telemetry_.track_ms.add(track_ms);
      telemetry_.end_to_end_ms.add(end_to_end_ms);
      return result;
    };
    stages.keyframe = [&](const RgbdFrame& frame, const Features& features, const TrackResult& result) {
      const Stopwatch t;
      // Same depth as the odometry's keyframe, i.e. with its scale correction.
      const cv::Mat depth = result.depth_scale == 1.0 ? frame.depth : cv::Mat(frame.depth * result.depth_scale);
      if (r.backend) {
        r.backend->addKeyframe({frame.id, frame.timestamp, features, depth, result.reference_id, result.T_ref_cam});
      }
      r.clouds.add(frame.id, frame.color, depth, r.camera, result.T_world_cam);
      PointCloud display = cloudFromRgbd(frame.color, depth, r.camera, Pose::Identity(), kDisplayCloudStride);
      r.keyframe_ids.push_back(frame.id);

      std::unordered_map<std::uint64_t, Pose> poses;
      std::vector<std::pair<std::uint64_t, std::uint64_t>> loops;
      if (r.backend) {
        for (const std::uint64_t id : r.keyframe_ids) {
          if (const auto pose = r.backend->keyframePose(id)) poses.emplace(id, *pose);
        }
        for (const LoopClosure& loop : r.backend->loopClosures()) loops.emplace_back(loop.query_id, loop.match_id);
      }
      std::lock_guard lock(mutex_);
      if (r.backend) {
        keyframe_poses_ = std::move(poses);
        loop_edges_ = std::move(loops);
      } else {
        keyframe_poses_.emplace(frame.id, result.T_world_cam);
      }
      clouds_.emplace_back(frame.id, std::move(display));
      telemetry_.keyframes = r.keyframe_ids.size();
      telemetry_.loops = loop_edges_.size();
      telemetry_.keyframe_ms.add(t.elapsedMs());
    };

    PipelineConfig pipeline_config;
    pipeline_config.drop_frames = !cfg.every_frame;
    pipeline_config.counters = &counters_;
    const PipelineReport report = runPipeline(stages, pipeline_config);

    // Results, computed as in neuroslam_run.
    RunResult res;
    res.frames = report.frames.size();
    res.captured = report.captured;
    res.dropped = report.capture_queue.dropped;
    res.wall_s = report.wall_s;
    res.stream_s = report.stream_s;
    res.end_to_end_p50_ms = report.end_to_end_ms.percentile(50);
    res.end_to_end_p95_ms = report.end_to_end_ms.percentile(95);
    res.keyframes = r.keyframe_ids.size();
    res.loops = r.backend ? r.backend->loopClosures().size() : 0;
    Trajectory odometry_trajectory;
    for (const TrackedFrame& f : report.frames) {
      res.lost += f.result.status == TrackStatus::Lost;
      odometry_trajectory.push_back({f.timestamp, f.result.T_world_cam});
      res.trajectory.push_back({f.timestamp, r.backend ? r.backend->correctedPose(f.id, f.result) : f.result.T_world_cam});
    }
    Pose T_gt_est = Pose::Identity();
    if (groundtruth) {
      res.final = accuracy(res.trajectory, *groundtruth, &T_gt_est);
      res.odometry = r.backend ? accuracy(odometry_trajectory, *groundtruth) : res.final;
      // Same lines as the command-line apps, for logs.
      if (res.odometry) {
        if (r.backend) {
          app::printAccuracy("odometry only", odometry_trajectory, *groundtruth);
          app::printAccuracy("with backend", res.trajectory, *groundtruth);
        } else {
          app::printAccuracy("odometry", res.trajectory, *groundtruth);
        }
        std::fflush(stdout);
      }
    }

    std::lock_guard lock(mutex_);
    if (groundtruth && res.final) {
      // Show ground truth with the ATE alignment (estimate frame).
      groundtruth_ = transformedPositions(*groundtruth, T_gt_est.inverse());
    }
    result_ = std::move(res);
    message_ = "Finished";
    state_ = SessionState::Finished;
  } catch (const std::exception& e) {
    std::lock_guard lock(mutex_);
    message_ = e.what();
    state_ = SessionState::Failed;
  }
}

MapExport Session::exportMap(const std::filesystem::path& path, double voxel_m, bool remove_outliers) const {
  if (state_ != SessionState::Finished) throw std::logic_error("export needs a finished run");
  std::lock_guard lock(mutex_);
  if (!run_) throw std::logic_error("no map");
  MapExport out;
  const PointCloud raw = run_->clouds.assemble(run_->backend ? &*run_->backend : nullptr);
  out.raw = raw.size();
  PointCloud cloud = voxelDownsample(raw, voxel_m);
  out.voxelized = cloud.size();
  if (remove_outliers) cloud = removeStatisticalOutliers(cloud);
  out.filtered = cloud.size();
  app::writeMap(path, cloud);
  return out;
}

}  // namespace neuroslam::studio
