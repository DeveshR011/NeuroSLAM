// neuroslam_vo — sequential visual odometry / SLAM + mapping on a TUM RGB-D
// sequence, with evaluation. One thread; the reference for every accuracy number.
//
//   neuroslam_vo <tum_sequence_dir> [options]
//     --out FILE         trajectory output, TUM format         (default trajectory.txt)
//     --map FILE         export the keyframe point-cloud map (.ply or .pcd)
//     --features NAME    orb | superpoint | disk                (default orb)
//     --matcher NAME     ratio | lightglue (SuperPoint only)    (default ratio)
//     --backend-matcher NAME  matcher for the backend's keyframe pairs (default: --matcher)
//     --max-features N   keypoints per frame; also LightGlue's static size (default 1000)
//     --depth NAME       sensor | neural                        (default sensor)
//     --device NAME      cpu | dml | cuda, for the neural models (default: the build's GPU)
//     --models DIR       ONNX model directory                   (default models)
//     --depth-model NAME da2-s | da2-b | da2-s-fp16 | da2-s-int8, metric models (default da2-s)
//     --depth-height N   depth network input height, multiple of 14 (default 392)
//     --depth-edge R     skip keypoints whose 3x3 depth spans > R of their depth (default 0 = off)
//     --depth-align A    rescale each keyframe's depth by its scale estimate^A against the
//                        current keyframe, 0..1 (for --depth neural; default 0 = off)
//     --frame-to-frame   track against the previous frame instead of keyframes
//     --icp MODE         off | refine (PnP pose refined by ICP on the depth) | only
//                        (ICP from a constant-velocity guess, no feature matching) (default off)
//     --icp-method NAME  point | plane (point-to-point / point-to-plane)  (default plane)
//     --slam             run the backend: local bundle adjustment + loop closure
//     --ba-window N      keyframes in local BA, 0 = off          (default 8)
//     --no-loops         backend without loop closure
//     --vocab FILE       BoW vocabulary (default <models>/vocab_<features>.bin)
//     --metrics FILE     write every result below as JSON
//     --map-eval         score the keyframe map against a reference cloud built
//                        from ground-truth poses and Kinect depth (raw, voxel
//                        grid, voxel grid + statistical or radius outlier removal)
//
// With --depth neural the network's depth replaces the Kinect depth everywhere
// (tracking and mapping), i.e. an RGB-only run. The sensor depth is then used
// only to score the network: its depth error, the spread of the keyframes' depth
// scale, and the error of the odometry's per-frame scale estimates. If the
// sequence has groundtruth.txt, ATE and RPE are printed (for --slam: odometry
// alone and with the backend). Per-stage latency is always printed.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "app_support.hpp"
#include "backend/slam_backend.hpp"
#include "core/latency.hpp"
#include "depth/neural_depth.hpp"
#include "eval/depth_metrics.hpp"
#include "eval/metrics.hpp"
#include "features/matcher.hpp"
#include "features/disk.hpp"
#include "features/orb.hpp"
#include "features/superpoint.hpp"
#include "io/tum_dataset.hpp"
#include "mapping/point_cloud.hpp"
#include "odometry/rgbd_odometry.hpp"

namespace fs = std::filesystem;
using namespace neuroslam;
using app::printStage;

namespace {

constexpr double kMapVoxelM = 0.01;
// Radius outlier removal, scored by --map-eval: a point needs this many
// others within this radius (PCL's RadiusOutlierRemoval).
constexpr double kRadiusFilterM = 0.05;
constexpr int kRadiusFilterNeighbors = 8;

struct Options {
  fs::path sequence;
  fs::path trajectory = "trajectory.txt";
  fs::path map;
  fs::path models = "models";
  fs::path vocabulary;
  std::string features = "orb";
  std::string matcher = "ratio";
  std::string backend_matcher;  // empty = matcher
  int max_features = 1000;
  std::string depth = "sensor";
  Device device = gpuDevice();
  std::string depth_model = "da2-s";
  int depth_height = 392;
  double depth_edge = 0.0;
  double depth_align = 0.0;
  bool frame_to_frame = false;
  std::string icp = "off";
  std::string icp_method = "plane";
  bool slam = false;
  int ba_window = 8;
  bool loops = true;
  fs::path metrics;
  bool map_eval = false;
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
    else if (arg == "--matcher") o.matcher = value();
    else if (arg == "--backend-matcher") o.backend_matcher = value();
    else if (arg == "--max-features") o.max_features = std::stoi(value());
    else if (arg == "--depth") o.depth = value();
    else if (arg == "--device") o.device = parseDevice(value());
    else if (arg == "--models") o.models = value();
    else if (arg == "--threads") setInferenceThreads(std::stoi(value()));
    else if (arg == "--depth-model") o.depth_model = value();
    else if (arg == "--depth-height") o.depth_height = std::stoi(value());
    else if (arg == "--depth-edge") o.depth_edge = std::stod(value());
    else if (arg == "--depth-align") o.depth_align = std::stod(value());
    else if (arg == "--frame-to-frame") o.frame_to_frame = true;
    else if (arg == "--icp") o.icp = value();
    else if (arg == "--icp-method") o.icp_method = value();
    else if (arg == "--slam") o.slam = true;
    else if (arg == "--ba-window") o.ba_window = std::stoi(value());
    else if (arg == "--no-loops") o.loops = false;
    else if (arg == "--vocab") o.vocabulary = value();
    else if (arg == "--metrics") o.metrics = value();
    else if (arg == "--map-eval") o.map_eval = true;
    else throw std::invalid_argument("unknown option " + arg);
  }
  if (o.features != "orb" && o.features != "superpoint" && o.features != "disk")
    throw std::invalid_argument("--features: orb | superpoint | disk");
  if (o.depth != "sensor" && o.depth != "neural") throw std::invalid_argument("--depth: sensor | neural");
  if (o.max_features < 1) throw std::invalid_argument("--max-features must be positive");
  if (o.depth_align < 0.0 || o.depth_align > 1.0) throw std::invalid_argument("--depth-align: 0..1");
  if (depthModel(o.depth_model).output != DepthOutput::MetricDepth) {
    throw std::invalid_argument("--depth-model " + o.depth_model +
                                " predicts relative depth; tracking needs a metric model (da2-s, da2-b)");
  }
  if (o.backend_matcher.empty()) o.backend_matcher = o.matcher;
  for (const auto& m : {o.matcher, o.backend_matcher}) {
    if (m != "ratio" && m != "lightglue") throw std::invalid_argument("--matcher: ratio | lightglue");
    if (m == "lightglue" && o.features != "superpoint")
      throw std::invalid_argument("LightGlue matches SuperPoint features: add --features superpoint");
  }
  if (o.slam && o.frame_to_frame) throw std::invalid_argument("--slam needs keyframe tracking");
  if (o.icp != "off" && o.icp != "refine" && o.icp != "only") throw std::invalid_argument("--icp: off | refine | only");
  if (o.icp_method != "point" && o.icp_method != "plane") throw std::invalid_argument("--icp-method: point | plane");
  if (o.icp == "only" && o.matcher != "ratio") {
    throw std::invalid_argument("--icp only tracks without feature matching: drop --matcher");
  }
  if (o.icp == "only" && o.depth_align > 0.0) {
    throw std::invalid_argument("--depth-align needs PnP inliers, which --icp only does not have");
  }
  if (o.vocabulary.empty()) o.vocabulary = o.models / ("vocab_" + o.features + ".bin");
  return o;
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
  app::JsonObject json() const {
    app::JsonObject j;
    j.add("abs_rel", abs_rel / frames).add("rmse_m", rmse / frames).add("delta1", delta1 / frames);
    return j.add("scale", scale / frames);
  }
};

/// Spread of per-keyframe depth scales against the Kinect (the factor that
/// would make each keyframe's depth metric). A constant factor is harmless
/// (Sim(3) absorbs it); its variation within the sequence is the drift.
app::JsonObject scaleDrift(const char* label, std::vector<double> scales) {
  app::JsonObject j;
  if (scales.empty()) return j;
  const double n = static_cast<double>(scales.size());
  double mean = 0.0, var = 0.0;
  for (const double s : scales) mean += s;
  mean /= n;
  for (const double s : scales) var += (s - mean) * (s - mean);
  const double cv = std::sqrt(var / n) / mean;
  std::sort(scales.begin(), scales.end());
  const double p10 = scales[scales.size() / 10], p90 = scales[scales.size() * 9 / 10];
  std::printf("  %-14s mean %.3f   CV %.1f%%   p10 %.3f   p90 %.3f   p90/p10 %.3f\n", label, mean, cv * 100, p10, p90,
              p90 / p10);
  j.add("mean", mean).add("cv", cv).add("p10", p10).add("p90", p90);
  return j;
}

/// Error of the odometry's depth-scale estimates, log(estimate / ideal), where
/// the ideal is the frame's network-to-Kinect factor over that of the depth its
/// keyframe stored. With --depth-align 1, these errors are what accumulates.
app::JsonObject estimateError(const char* label, const std::vector<double>& log_errors) {
  app::JsonObject j;
  if (log_errors.empty()) return j;
  const double n = static_cast<double>(log_errors.size());
  double mean = 0.0, var = 0.0;
  for (const double e : log_errors) mean += e;
  mean /= n;
  for (const double e : log_errors) var += (e - mean) * (e - mean);
  const double sd = std::sqrt(var / n);
  std::printf("  %-14s n %zu   mean %+.2f%%   std %.2f%%\n", label, log_errors.size(), mean * 100, sd * 100);
  return j.add("n", n).add("mean", mean).add("std", sd);
}

/// Autocorrelation of the keyframes' log depth scale at a few lags: near 1
/// for a slow drift, near 0 for scale noise that does not persist.
app::JsonObject scaleAutocorrelation(const std::vector<double>& scales) {
  app::JsonObject j;
  std::vector<double> logs;
  for (const double s : scales) logs.push_back(std::log(s));
  double mean = 0.0, var = 0.0;
  for (const double l : logs) mean += l;
  mean /= static_cast<double>(logs.size());
  for (const double l : logs) var += (l - mean) * (l - mean);
  std::printf("  autocorrelation of the network's log scale:");
  for (const int lag : {1, 5, 10, 20}) {
    if (lag >= static_cast<int>(logs.size()) || var <= 0.0) break;
    double c = 0.0;
    for (std::size_t i = 0; i + lag < logs.size(); ++i) c += (logs[i] - mean) * (logs[i + lag] - mean);
    std::printf("   lag %d %.2f", lag, c / var);
    j.add("lag" + std::to_string(lag), c / var);
  }
  std::printf("\n");
  return j;
}

/// Distances from one cloud to another: accuracy of a map against a reference
/// (map -> reference) and completeness (reference -> map).
app::JsonObject scoreMap(const char* label, const PointCloud& map, const PointCloud& reference) {
  constexpr float kInlierM = 0.05f;
  std::vector<float> accuracy = nearestDistances(map, reference);
  const std::vector<float> completeness = nearestDistances(reference, map);
  double mean = 0.0;
  for (const float d : accuracy) mean += d;
  mean /= static_cast<double>(accuracy.size());
  const auto over = std::count_if(accuracy.begin(), accuracy.end(), [](float d) { return d > kInlierM; });
  const auto covered = std::count_if(completeness.begin(), completeness.end(), [](float d) { return d <= kInlierM; });
  std::sort(accuracy.begin(), accuracy.end());
  const double median = accuracy[accuracy.size() / 2];
  const double p90 = accuracy[accuracy.size() * 9 / 10];
  const double outlier_share = static_cast<double>(over) / static_cast<double>(accuracy.size());
  const double completeness_share = static_cast<double>(covered) / static_cast<double>(completeness.size());
  std::printf("  %-22s %9zu pts   accuracy mean %.2f cm, median %.2f cm, p90 %.2f cm, >5 cm %.2f%%   "
              "completeness(5 cm) %.1f%%\n",
              label, map.size(), mean * 100, median * 100, p90 * 100, outlier_share * 100, completeness_share * 100);
  app::JsonObject j;
  j.add("points", static_cast<double>(map.size())).add("accuracy_mean_m", mean).add("accuracy_median_m", median);
  j.add("accuracy_p90_m", p90).add("outliers_over_5cm", outlier_share).add("completeness_5cm", completeness_share);
  return j;
}

/// p_gt = scale * R * p + t, the ATE alignment applied to a map.
PointCloud alignCloud(const PointCloud& cloud, const AteResult& alignment) {
  PointCloud out = cloud;
  const Eigen::Matrix3f sR = (alignment.scale * alignment.T_gt_est.linear()).cast<float>();
  const Eigen::Vector3f t = alignment.T_gt_est.translation().cast<float>();
  for (ColoredPoint& p : out) {
    const Eigen::Vector3f q = sR * Eigen::Vector3f(p.x, p.y, p.z) + t;
    p.x = q.x(), p.y = q.y(), p.z = q.z();
  }
  return out;
}

int run(const Options& opt) {
  const TumSequence sequence = openTumSequence(opt.sequence);
  const auto groundtruth = app::loadGroundtruth(opt.sequence);
  if (opt.map_eval && !groundtruth) throw std::invalid_argument("--map-eval needs groundtruth.txt");
  std::printf("Sequence  %s  (%zu rgb-d frames)\n", opt.sequence.filename().string().c_str(), sequence.frames.size());
  std::printf("Config    features=%s max-features=%d matcher=%s depth=%s device=%s tracking=%s depth-edge=%.3f "
              "depth-align=%.2f backend=%s",
              opt.features.c_str(), opt.max_features, opt.matcher.c_str(), opt.depth.c_str(), deviceName(opt.device),
              opt.frame_to_frame ? "frame-to-frame" : "keyframe", opt.depth_edge, opt.depth_align,
              !opt.slam ? "off" : opt.loops ? "ba+loops" : "ba");
  if (opt.slam) std::printf(" backend-matcher=%s", opt.backend_matcher.c_str());
  std::printf("\n");

  const cv::Size image_size = loadFrame(sequence, 0).color.size();

  // Feature extractor: chosen here, consumed by odometry as plain Features.
  std::optional<OrbExtractor> orb;
  std::optional<SuperPointExtractor> superpoint;
  std::optional<DiskExtractor> disk;
  std::function<Features(const RgbdFrame&)> extract;
  if (opt.features == "orb") {
    orb.emplace(opt.max_features);
    extract = [&](const RgbdFrame& f) { return orb->extract(f.gray); };
  } else if (opt.features == "superpoint") {
    superpoint.emplace(opt.models / "superpoint.onnx", opt.device, image_size, opt.max_features);
    std::printf("SuperPoint model\n%s", superpoint->describe().c_str());
    extract = [&](const RgbdFrame& f) { return superpoint->extract(f.gray); };
  } else {
    disk.emplace(opt.models / "disk.onnx", opt.device, image_size, opt.max_features);
    std::printf("DISK model\n%s", disk->describe().c_str());
    extract = [&](const RgbdFrame& f) { return disk->extract(f.color); };
  }
  std::optional<NeuralDepth> depth_net;
  if (opt.depth == "neural") {
    depth_net.emplace(opt.models, depthModel(opt.depth_model), opt.device, image_size, opt.depth_height);
    std::printf("Depth model %s (input %dx%d)\n%s", opt.depth_model.c_str(), depth_net->inputSize().width,
                depth_net->inputSize().height,
                depth_net->describe().c_str());
  }

  // One LightGlue session serves tracking and the backend: this app is sequential.
  std::optional<LightGlueMatcher> lightglue;
  const bool track_lightglue = opt.matcher == "lightglue";
  if (track_lightglue || (opt.slam && opt.backend_matcher == "lightglue")) {
    lightglue.emplace(opt.models / kLightGlueModelFile, opt.device, image_size, 0.0f, opt.max_features);
    std::printf("LightGlue model\n%s", lightglue->describe().c_str());
  }

  OdometryParams odometry_params = opt.frame_to_frame ? OdometryParams::frameToFrame() : OdometryParams{};
  odometry_params.depth_edge_threshold = opt.depth_edge;
  odometry_params.depth_scale_alignment = opt.depth_align;
  odometry_params.icp_mode = opt.icp == "refine" ? IcpMode::Refine : opt.icp == "only" ? IcpMode::Only : IcpMode::Off;
  odometry_params.icp.method = opt.icp_method == "point" ? IcpMethod::PointToPoint : IcpMethod::PointToPlane;
  // Refine starts at the PnP pose; Only starts at a constant-velocity guess, so it needs a wider search.
  if (opt.icp == "only") odometry_params.icp.max_correspondence_m = 0.10;
  RgbdOdometry odometry(sequence.camera, odometry_params, track_lightglue ? &*lightglue : nullptr);
  // ICP-only odometry uses no features; the backend still does.
  const bool need_features = opt.icp != "only" || opt.slam;

  std::optional<Vocabulary> vocabulary;
  std::optional<SlamBackend> backend;
  if (opt.slam) {
    if (opt.loops) {
      vocabulary = app::loadVocabulary(opt.vocabulary);
      std::printf("Vocabulary %s (%d words)\n", opt.vocabulary.string().c_str(), vocabulary->wordCount());
    }
    BackendParams params;
    params.ba_window = opt.ba_window;
    params.loop_closure = opt.loops;
    backend.emplace(sequence.camera, vocabulary ? &*vocabulary : nullptr, params,
                    opt.backend_matcher == "lightglue" ? &*lightglue : nullptr);
  }

  LatencyStats load_ms, depth_ms, extract_ms, track_ms, backend_ms, map_ms, total_ms;
  TimingStats depth_split, feature_split, match_split;
  DepthScore depth_raw, depth_aligned;
  std::vector<double> kf_scale_raw, kf_scale_used;  // per keyframe, network depth vs Kinect
  std::size_t scale_missing = 0;                     // tracked frames without a depth-scale estimate
  std::vector<double> estimate_error, estimate_error_kf;  // log(estimate / ideal), all frames and new keyframes
  double reference_scale = 0.0;  // current keyframe's stored depth x this = Kinect scale
  struct Tracked {
    std::uint64_t id;
    double timestamp;
    TrackResult result;
  };
  std::vector<Tracked> tracked;
  app::KeyframeClouds clouds;
  PointCloud reference_raw;  // --map-eval: keyframes placed with ground truth, Kinect depth
  const bool build_map = !opt.map.empty() || opt.map_eval;
  std::size_t lost = 0, keyframes = 0;
  double correspondences = 0.0, inliers = 0.0;
  std::size_t icp_runs = 0, icp_accepted = 0;
  double icp_fitness = 0.0, icp_rmse = 0.0;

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

    const cv::Mat sensor_depth = frame.depth;
    double scale_vs_sensor = 0.0;  // network depth x this = Kinect scale (median ratio)
    if (depth_net) {
      cv::Mat predicted;
      timed(depth_ms, [&] { predicted = depth_net->predict(frame.color); });
      depth_split.add(depth_net->lastTiming());
      depth_raw.add(computeDepthMetrics(predicted, frame.depth, false));  // scored against the Kinect
      const DepthMetrics scaled = computeDepthMetrics(predicted, frame.depth, true);
      depth_aligned.add(scaled);
      scale_vs_sensor = scaled.scale;
      frame.depth = predicted;  // RGB-only from here on
    }

    Features features;
    if (need_features) timed(extract_ms, [&] { features = extract(frame); });
    if (superpoint) feature_split.add(superpoint->lastTiming());
    if (disk) feature_split.add(disk->lastTiming());

    TrackResult result;
    timed(track_ms, [&] { result = odometry.track(frame, features); });
    if (track_lightglue && result.status != TrackStatus::Initialized) match_split.add(lightglue->lastTiming());

    if (result.status == TrackStatus::Tracked && result.depth_scale_estimate == 0.0) ++scale_missing;
    if (depth_net && result.depth_scale_estimate > 0.0 && scale_vs_sensor > 0.0 && reference_scale > 0.0) {
      const double e = std::log(result.depth_scale_estimate * reference_scale / scale_vs_sensor);
      estimate_error.push_back(e);
      if (result.is_keyframe) estimate_error_kf.push_back(e);
    }
    if (result.is_keyframe) {
      reference_scale = scale_vs_sensor / result.depth_scale;
      ++keyframes;
      // The odometry's keyframe carries the depth-scale correction; the backend and the map get the same depth.
      if (result.depth_scale != 1.0) frame.depth = cv::Mat(frame.depth * result.depth_scale);
      if (depth_net) {
        kf_scale_raw.push_back(scale_vs_sensor);
        kf_scale_used.push_back(scale_vs_sensor / result.depth_scale);
      }
      if (backend) {
        timed(backend_ms, [&] {
          backend->addKeyframe(
              {frame.id, frame.timestamp, features, frame.depth, result.reference_id, result.T_ref_cam});
        });
      }
      if (build_map) {
        timed(map_ms, [&] { clouds.add(frame.id, frame.color, frame.depth, sequence.camera, result.T_world_cam); });
      }
      if (opt.map_eval) {
        if (const auto T_gt = app::groundtruthPoseAt(*groundtruth, frame.timestamp)) {
          const PointCloud ref = cloudFromRgbd(frame.color, sensor_depth, sequence.camera, *T_gt);
          reference_raw.insert(reference_raw.end(), ref.begin(), ref.end());
        }
      }
    }
    total_ms.add(frame_ms);
    if (result.status == TrackStatus::Lost) ++lost;
    correspondences += result.correspondences;
    inliers += result.inliers;
    if (result.icp_fitness > 0.0) {
      ++icp_runs;
      icp_fitness += result.icp_fitness;
      icp_rmse += result.icp_rmse_m;
    }
    if (result.icp_accepted) ++icp_accepted;
    tracked.push_back({frame.id, frame.timestamp, result});
  }
  const double wall_s = wall.elapsedMs() / 1000.0;

  Trajectory odometry_trajectory, final_trajectory;
  std::unordered_map<std::uint64_t, double> timestamp_of;
  for (const auto& t : tracked) {
    odometry_trajectory.push_back({t.timestamp, t.result.T_world_cam});
    final_trajectory.push_back({t.timestamp, backend ? backend->correctedPose(t.id, t.result) : t.result.T_world_cam});
    timestamp_of[t.id] = t.timestamp;
  }
  std::ofstream out(opt.trajectory);
  if (!out) throw std::runtime_error("cannot write " + opt.trajectory.string());
  writeTumTrajectory(out, final_trajectory);

  const double n = static_cast<double>(tracked.size());
  std::printf("Tracking  %zu/%zu frames tracked, %zu lost, %zu keyframes; mean %.0f correspondences, %.0f inliers\n",
              tracked.size() - lost, tracked.size(), lost, keyframes, correspondences / n, inliers / n);
  app::JsonObject icp_json;
  if (opt.icp != "off") {
    const double runs = std::max<double>(1.0, static_cast<double>(icp_runs));
    std::printf("ICP       %s, point-to-%s: accepted on %zu of %zu frames; mean fitness %.3f, RMSE %.2f cm\n",
                opt.icp.c_str(), opt.icp_method.c_str(), icp_accepted, tracked.size() - 1, icp_fitness / runs,
                icp_rmse / runs * 100);
    icp_json.add("method", opt.icp_method).add("runs", static_cast<double>(icp_runs));
    icp_json.add("accepted", static_cast<double>(icp_accepted)).add("fitness", icp_fitness / runs);
    icp_json.add("rmse_m", icp_rmse / runs);
  }
  if (backend) {
    std::printf("Backend   %zu keyframes, %zu loop closures\n", backend->keyframeCount(),
                backend->loopClosures().size());
  }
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
  if (track_lightglue) {
    printStage("  lightglue pre", match_split.pre);
    printStage("  lightglue inf", match_split.inf);
    printStage("  lightglue post", match_split.post);
  }
  printStage("backend (per kf)", backend_ms);
  if (backend) {
    printStage("  window match", backend->timing().window_matching_ms);
    printStage("  bundle adjust", backend->timing().bundle_adjustment_ms);
    printStage("  loop detect", backend->timing().loop_detection_ms);
    printStage("  pose graph", backend->timing().pose_graph_ms);
  }
  printStage("map (per kf)", map_ms);
  printStage("total", total_ms);
  std::printf("  throughput %.1f FPS end-to-end (incl. disk I/O and evaluation)\n", n / wall_s);
  std::printf("Trajectory written to %s\n", opt.trajectory.string().c_str());

  if (depth_net) {
    std::printf("Neural depth vs Kinect depth (mean over %d frames)\n", depth_raw.frames);
    depth_raw.print("metric (raw)");
    depth_aligned.print("median-scaled");
    std::printf("Keyframe depth scale vs Kinect (%zu keyframes; %zu tracked frames without an estimate)\n",
                kf_scale_raw.size(), scale_missing);
  }
  app::JsonObject scale_drift;
  if (depth_net) {
    scale_drift.add("raw", scaleDrift("network", kf_scale_raw));
    scale_drift.add("used", scaleDrift(opt.depth_align > 0.0 ? "aligned" : "used (= network)", kf_scale_used));
    scale_drift.add("missing_estimates", static_cast<double>(scale_missing));
    if (!kf_scale_raw.empty()) scale_drift.add("raw_autocorrelation", scaleAutocorrelation(kf_scale_raw));
    std::printf("Depth-scale estimates vs Kinect, log(estimate / ideal)\n");
    scale_drift.add("estimate_log_error", estimateError("all frames", estimate_error));
    scale_drift.add("estimate_log_error_keyframes", estimateError("new keyframes", estimate_error_kf));
  }

  app::JsonObject metrics;
  metrics.add("sequence", opt.sequence.filename().string()).add("features", opt.features).add("depth", opt.depth);
  metrics.add("matcher", opt.matcher).add("backend_matcher", opt.slam ? opt.backend_matcher : "none");
  metrics.add("max_features", static_cast<double>(opt.max_features));
  metrics.add("device", deviceName(opt.device)).add("depth_edge", opt.depth_edge);
  metrics.add("depth_align", opt.depth_align);
  metrics.add("depth_model", opt.depth == "neural" ? opt.depth_model : "none");
  metrics.add("tracking", opt.frame_to_frame ? "frame-to-frame" : "keyframe");
  metrics.add("icp_mode", opt.icp);
  if (opt.icp != "off") metrics.add("icp", icp_json);
  metrics.add("backend", !opt.slam ? "off" : opt.loops ? "ba+loops" : "ba");
  metrics.add("frames", n).add("lost", static_cast<double>(lost)).add("keyframes", static_cast<double>(keyframes));
  metrics.add("correspondences", correspondences / n).add("inliers", inliers / n);
  metrics.add("loops", backend ? static_cast<double>(backend->loopClosures().size()) : 0.0);
  metrics.add("fps", n / wall_s);
  app::JsonObject latency;
  latency.add("load", app::latencyJson(load_ms)).add("depth", app::latencyJson(depth_ms));
  latency.add("depth_inference", app::latencyJson(depth_split.inf)).add("extract", app::latencyJson(extract_ms));
  latency.add("extract_inference", app::latencyJson(feature_split.inf)).add("track", app::latencyJson(track_ms));
  latency.add("backend_per_kf", app::latencyJson(backend_ms)).add("map_per_kf", app::latencyJson(map_ms));
  latency.add("total", app::latencyJson(total_ms));
  if (track_lightglue) latency.add("match_inference", app::latencyJson(match_split.inf));
  if (backend) {
    latency.add("window_matching", app::latencyJson(backend->timing().window_matching_ms));
    latency.add("bundle_adjustment", app::latencyJson(backend->timing().bundle_adjustment_ms));
    latency.add("loop_detection", app::latencyJson(backend->timing().loop_detection_ms));
    latency.add("pose_graph", app::latencyJson(backend->timing().pose_graph_ms));
  }
  metrics.add("latency_ms", latency);
  if (depth_net) {
    metrics.add("depth_raw", depth_raw.json()).add("depth_scaled", depth_aligned.json());
    metrics.add("keyframe_depth_scale", scale_drift);
  }

  if (groundtruth) {
    if (backend) {
      app::printAccuracy("odometry only", odometry_trajectory, *groundtruth);
      app::printAccuracy(opt.loops ? "with backend (BA + loop closure)" : "with backend (BA)", final_trajectory,
                         *groundtruth);
      app::printLoopCheck(backend->loopClosures(), timestamp_of, *groundtruth);
      if (const auto loops = app::checkLoops(backend->loopClosures(), timestamp_of, *groundtruth)) {
        app::JsonObject j;
        j.add("checked", static_cast<double>(loops->checked)).add("trans_median_m", loops->trans_median_m);
        j.add("trans_max_m", loops->trans_max_m).add("rot_max_deg", loops->rot_max_deg);
        metrics.add("loop_check", j.add("over_10cm", static_cast<double>(loops->over_10cm)));
      }
    } else {
      app::printAccuracy("odometry", final_trajectory, *groundtruth);
    }
    metrics.add("odometry", app::accuracyJson(odometry_trajectory, *groundtruth));
    metrics.add("final", app::accuracyJson(final_trajectory, *groundtruth));
  }

  if (build_map) {
    const Stopwatch t;
    const PointCloud raw = clouds.assemble(backend ? &*backend : nullptr);
    const PointCloud voxelized = voxelDownsample(raw, kMapVoxelM);
    const PointCloud filtered = removeStatisticalOutliers(voxelized);
    std::printf("Map       %zu raw points -> %zu after %.0f cm voxel grid -> %zu after outlier removal (%.0f ms)\n",
                raw.size(), voxelized.size(), kMapVoxelM * 100, filtered.size(), t.elapsedMs());
    // Scored only: the exported map keeps the statistical filter.
    const PointCloud radius_filtered = opt.map_eval ? removeRadiusOutliers(voxelized, kRadiusFilterM,
                                                                           kRadiusFilterNeighbors)
                                                    : PointCloud{};
    if (!opt.map.empty()) {
      app::writeMap(opt.map, filtered);
      std::printf("Map written to %s\n", opt.map.string().c_str());
    }
    if (opt.map_eval) {
      // Network depth has no reliable metric scale, so its map is aligned with Sim(3), as its ATE.
      const bool sim3 = opt.depth == "neural";
      const AteResult alignment = computeAte(final_trajectory, *groundtruth, 0.02, sim3);
      const PointCloud reference = voxelDownsample(reference_raw, kMapVoxelM);
      std::printf("Map vs reference (ground-truth poses + Kinect depth, %zu pts, %s alignment)\n", reference.size(),
                  sim3 ? "Sim(3)" : "SE(3)");
      app::JsonObject map_json;
      map_json.add("alignment", sim3 ? "sim3" : "se3").add("reference_points", static_cast<double>(reference.size()));
      map_json.add("raw", scoreMap("raw (no filtering)", alignCloud(raw, alignment), reference));
      map_json.add("voxel", scoreMap("voxel grid", alignCloud(voxelized, alignment), reference));
      map_json.add("filtered", scoreMap("voxel grid + outliers", alignCloud(filtered, alignment), reference));
      map_json.add("radius", scoreMap("voxel grid + radius", alignCloud(radius_filtered, alignment), reference));
      metrics.add("map", map_json);
    }
  }

  if (!opt.metrics.empty()) {
    std::ofstream out_metrics(opt.metrics);
    if (!out_metrics) throw std::runtime_error("cannot write " + opt.metrics.string());
    out_metrics << metrics.str() << '\n';
    std::printf("Metrics written to %s\n", opt.metrics.string().c_str());
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(parseArgs(argc, argv));
  } catch (const std::invalid_argument& e) {
    std::cerr << "error: " << e.what() << "\nusage: neuroslam_vo <tum_sequence_dir> [--out FILE] [--map FILE]"
              << " [--features orb|superpoint|disk] [--matcher ratio|lightglue] [--backend-matcher ratio|lightglue]"
              << " [--max-features N] [--depth sensor|neural] [--device cpu|dml|cuda] [--threads N] [--models DIR]"
              << " [--depth-model NAME] [--depth-height N] [--depth-edge R] [--depth-align A] [--frame-to-frame] [--slam] [--ba-window N] [--no-loops]"
              << " [--icp off|refine|only] [--icp-method point|plane]"
              << " [--vocab FILE] [--metrics FILE] [--map-eval]\n";
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
