// neuroslam_vo — visual odometry + mapping on a TUM RGB-D sequence, with evaluation.
//
//   neuroslam_vo <tum_sequence_dir> [options]
//     --out FILE         trajectory output, TUM format         (default trajectory.txt)
//     --map FILE         export the keyframe point-cloud map (.ply or .pcd)
//     --features NAME    orb | superpoint                       (default orb)
//     --depth NAME       sensor | neural                        (default sensor)
//     --device NAME      cpu | dml, for the neural models       (default dml)
//     --models DIR       ONNX model directory                   (default models)
//     --depth-height N   depth network input height, multiple of 14 (default 392)
//     --depth-edge R     skip keypoints whose 3x3 depth spans > R of their depth (default 0 = off)
//     --frame-to-frame   track against the previous frame instead of keyframes
//
// With --depth neural the network's depth replaces the Kinect depth everywhere
// (tracking and mapping), i.e. an RGB-only run. The sensor depth is then used
// only to score the network. If the sequence has groundtruth.txt, ATE and RPE
// are printed. Per-stage latency is always printed.

#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

#include "core/latency.hpp"
#include "depth/neural_depth.hpp"
#include "eval/depth_metrics.hpp"
#include "eval/metrics.hpp"
#include "features/orb.hpp"
#include "features/superpoint.hpp"
#include "io/tum_dataset.hpp"
#include "mapping/point_cloud.hpp"
#include "odometry/rgbd_odometry.hpp"

namespace fs = std::filesystem;
using namespace neuroslam;

namespace {

constexpr int kMaxFeatures = 1000;
constexpr double kMapVoxelM = 0.01;

struct Options {
  fs::path sequence;
  fs::path trajectory = "trajectory.txt";
  fs::path map;
  fs::path models = "models";
  std::string features = "orb";
  std::string depth = "sensor";
  Device device = Device::DirectML;
  int depth_height = 392;
  double depth_edge = 0.0;
  bool frame_to_frame = false;
};

Options parseArgs(int argc, char** argv) {
  if (argc < 2) throw std::invalid_argument("missing sequence directory");
  Options o;
  o.sequence = argv[1];
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
      return argv[++i];
    };
    if (arg == "--out") o.trajectory = value();
    else if (arg == "--map") o.map = value();
    else if (arg == "--features") o.features = value();
    else if (arg == "--depth") o.depth = value();
    else if (arg == "--device") o.device = parseDevice(value());
    else if (arg == "--models") o.models = value();
    else if (arg == "--depth-height") o.depth_height = std::stoi(value());
    else if (arg == "--depth-edge") o.depth_edge = std::stod(value());
    else if (arg == "--frame-to-frame") o.frame_to_frame = true;
    else throw std::invalid_argument("unknown option " + arg);
  }
  if (o.features != "orb" && o.features != "superpoint") throw std::invalid_argument("--features: orb | superpoint");
  if (o.depth != "sensor" && o.depth != "neural") throw std::invalid_argument("--depth: sensor | neural");
  return o;
}

void printStage(const char* name, const LatencyStats& s) {
  if (s.count() == 0) return;
  std::printf("  %-14s mean %7.2f ms   p50 %7.2f ms   p95 %7.2f ms\n", name, s.mean(), s.percentile(50),
              s.percentile(95));
}

struct TimingStats {
  LatencyStats pre, inf, post;
  void add(const InferenceTiming& t) {
    pre.add(t.preprocess_ms);
    inf.add(t.inference_ms);
    post.add(t.postprocess_ms);
  }
};

struct DepthScore {
  double abs_rel = 0, rmse = 0, delta1 = 0, scale = 0;
  int frames = 0;
  void add(const DepthMetrics& m) {
    abs_rel += m.abs_rel, rmse += m.rmse_m, delta1 += m.delta1, scale += m.scale;
    ++frames;
  }
  void print(const char* label) const {
    std::printf("  %-14s AbsRel %.4f   RMSE %.4f m   d<1.25 %.3f   scale %.3f\n", label, abs_rel / frames,
                rmse / frames, delta1 / frames, scale / frames);
  }
};

void writeMap(const fs::path& path, const PointCloud& cloud) {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("cannot write " + path.string());
  if (path.extension() == ".pcd") writePcd(out, cloud);
  else writePly(out, cloud);
}

int run(const Options& opt) {
  const TumSequence sequence = openTumSequence(opt.sequence);
  std::printf("Sequence  %s  (%zu rgb-d frames)\n", opt.sequence.filename().string().c_str(), sequence.frames.size());
  std::printf("Config    features=%s depth=%s device=%s tracking=%s depth-edge=%.3f\n", opt.features.c_str(),
              opt.depth.c_str(), deviceName(opt.device), opt.frame_to_frame ? "frame-to-frame" : "keyframe",
              opt.depth_edge);

  const cv::Size image_size = loadFrame(sequence, 0).color.size();

  // Feature extractor: chosen here, consumed by odometry as plain Features.
  std::optional<OrbExtractor> orb;
  std::optional<SuperPointExtractor> superpoint;
  std::function<Features(const cv::Mat&)> extract;
  if (opt.features == "orb") {
    orb.emplace(kMaxFeatures);
    extract = [&](const cv::Mat& gray) { return orb->extract(gray); };
  } else {
    superpoint.emplace(opt.models / "superpoint.onnx", opt.device, image_size, kMaxFeatures);
    std::printf("SuperPoint model\n%s", superpoint->describe().c_str());
    extract = [&](const cv::Mat& gray) { return superpoint->extract(gray); };
  }
  std::optional<NeuralDepth> depth_net;
  if (opt.depth == "neural") {
    depth_net.emplace(opt.models / "depth_anything_v2_vits_indoor_dynamic.onnx", opt.device, image_size,
                      opt.depth_height);
    std::printf("Depth model (input %dx%d)\n%s", depth_net->inputSize().width, depth_net->inputSize().height,
                depth_net->describe().c_str());
  }

  OdometryParams odometry_params = opt.frame_to_frame ? OdometryParams::frameToFrame() : OdometryParams{};
  odometry_params.depth_edge_threshold = opt.depth_edge;
  RgbdOdometry odometry(sequence.camera, odometry_params);

  LatencyStats load_ms, depth_ms, extract_ms, track_ms, map_ms, total_ms;
  TimingStats depth_split, feature_split;
  DepthScore depth_raw, depth_aligned;
  Trajectory trajectory;
  PointCloud map_cloud;
  std::size_t lost = 0, keyframes = 0;
  double correspondences = 0.0, inliers = 0.0;

  const Stopwatch wall;
  for (std::size_t i = 0; i < sequence.frames.size(); ++i) {
    double frame_ms = 0.0;
    auto timed = [&](LatencyStats& stats, auto&& fn) {
      const Stopwatch t;
      fn();
      const double ms = t.elapsedMs();
      stats.add(ms);
      frame_ms += ms;
    };

    RgbdFrame frame;
    timed(load_ms, [&] { frame = loadFrame(sequence, i); });

    if (depth_net) {
      cv::Mat predicted;
      timed(depth_ms, [&] { predicted = depth_net->predict(frame.color); });
      depth_split.add(depth_net->lastTiming());
      depth_raw.add(computeDepthMetrics(predicted, frame.depth, false));  // scored against the Kinect
      depth_aligned.add(computeDepthMetrics(predicted, frame.depth, true));
      frame.depth = predicted;  // RGB-only from here on
    }

    Features features;
    timed(extract_ms, [&] { features = extract(frame.gray); });
    if (superpoint) feature_split.add(superpoint->lastTiming());

    TrackResult result;
    timed(track_ms, [&] { result = odometry.track(frame, features); });

    if (result.is_keyframe) {
      ++keyframes;
      if (!opt.map.empty()) {
        timed(map_ms, [&] {
          const PointCloud cloud = cloudFromRgbd(frame.color, frame.depth, sequence.camera, result.T_world_cam);
          map_cloud.insert(map_cloud.end(), cloud.begin(), cloud.end());
        });
      }
    }
    total_ms.add(frame_ms);
    if (result.status == TrackStatus::Lost) ++lost;
    correspondences += result.correspondences;
    inliers += result.inliers;
    trajectory.push_back({frame.timestamp, result.T_world_cam});
  }
  const double wall_s = wall.elapsedMs() / 1000.0;

  std::ofstream out(opt.trajectory);
  if (!out) throw std::runtime_error("cannot write " + opt.trajectory.string());
  writeTumTrajectory(out, trajectory);

  const double n = static_cast<double>(trajectory.size());
  std::printf("Tracking  %zu/%zu frames tracked, %zu lost, %zu keyframes; mean %.0f correspondences, %.0f inliers\n",
              trajectory.size() - lost, trajectory.size(), lost, keyframes, correspondences / n, inliers / n);
  std::printf("Latency per frame (wall clock)\n");
  printStage("load", load_ms);
  printStage("depth", depth_ms);
  printStage("  preprocess", depth_split.pre);
  printStage("  inference", depth_split.inf);
  printStage("  postprocess", depth_split.post);
  printStage(opt.features.c_str(), extract_ms);
  printStage("  preprocess", feature_split.pre);
  printStage("  inference", feature_split.inf);
  printStage("  postprocess", feature_split.post);
  printStage("track", track_ms);
  printStage("map (per kf)", map_ms);
  printStage("total", total_ms);
  std::printf("  throughput %.1f FPS end-to-end (incl. disk I/O and evaluation)\n", n / wall_s);
  std::printf("Trajectory written to %s\n", opt.trajectory.string().c_str());

  if (depth_net) {
    std::printf("Neural depth vs Kinect depth (mean over %d frames)\n", depth_raw.frames);
    depth_raw.print("metric (raw)");
    depth_aligned.print("median-scaled");
  }

  if (!opt.map.empty()) {
    const Stopwatch t;
    const PointCloud voxelized = voxelDownsample(map_cloud, kMapVoxelM);
    const PointCloud filtered = removeStatisticalOutliers(voxelized);
    writeMap(opt.map, filtered);
    std::printf("Map       %zu raw points -> %zu after %.0f cm voxel grid -> %zu after outlier removal (%.0f ms)\n",
                map_cloud.size(), voxelized.size(), kMapVoxelM * 100, filtered.size(), t.elapsedMs());
    std::printf("Map written to %s\n", opt.map.string().c_str());
  }

  const fs::path gt_path = opt.sequence / "groundtruth.txt";
  if (fs::exists(gt_path)) {
    std::ifstream gt_in(gt_path);
    const Trajectory groundtruth = parseTumTrajectory(gt_in);
    const AteResult ate = computeAte(trajectory, groundtruth);
    const AteResult ate_sim3 = computeAte(trajectory, groundtruth, 0.02, /*align_scale=*/true);
    const RpeResult rpe = computeRpe(trajectory, groundtruth);
    std::printf("Accuracy vs groundtruth\n");
    std::printf("  ATE RMSE   %.4f m   (max %.4f m, %zu poses)\n", ate.rmse_m, ate.max_m, ate.pairs);
    std::printf("  ATE Sim3   %.4f m   (scale %.3f)\n", ate_sim3.rmse_m, ate_sim3.scale);
    std::printf("  RPE (1 s)  %.4f m   %.3f deg   (%zu pairs)\n", rpe.trans_rmse_m, rpe.rot_rmse_deg, rpe.pairs);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(parseArgs(argc, argv));
  } catch (const std::invalid_argument& e) {
    std::cerr << "error: " << e.what() << "\nusage: neuroslam_vo <tum_sequence_dir> [--out FILE] [--map FILE]"
              << " [--features orb|superpoint] [--depth sensor|neural] [--device cpu|dml] [--models DIR]"
              << " [--depth-height N] [--depth-edge R] [--frame-to-frame]\n";
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
