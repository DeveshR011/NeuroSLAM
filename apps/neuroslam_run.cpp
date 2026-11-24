// neuroslam_run — the concurrent runtime: capture, perception, tracking and the
// SLAM backend on separate threads with bounded queues, fed by a live camera or
// by a dataset replayed in real time.
//
//   neuroslam_run --source tum:DIR | camera:N [options]
//     --calib FILE       OpenCV calibration file (required for camera:N)
//     --fps F            replay / requested camera rate          (default 30)
//     --duration S       stop after S seconds; 0 = one pass (tum) (default 0; camera 30)
//     --pingpong         replay forward, backward, ... (needs --duration)
//     --no-pacing        replay as fast as frames load
//     --features NAME    orb | superpoint                         (default orb)
//     --matcher NAME     ratio | lightglue (SuperPoint only)      (default ratio)
//     --backend-matcher NAME  for the backend's keyframe pairs    (default: --matcher)
//     --max-features N   keypoints per frame; LightGlue's static size (default 1000)
//     --depth NAME       sensor | neural; camera input needs neural (default sensor)
//     --device NAME      cpu | dml                                (default dml)
//     --models DIR       ONNX models and vocabularies             (default models)
//     --depth-model NAME da2-s | da2-b | da2-s-fp16 | da2-s-int8 (default da2-s)
//     --depth-height N   depth network input height              (default 392)
//     --depth-edge R     skip keypoints on depth edges           (default 0 = off)
//     --depth-align A    rescale each keyframe's depth by its scale estimate^A against the
//                        current keyframe, 0..1 (for --depth neural; default 0 = off)
//     --icp MODE         off | refine | only: ICP on the depth images (see neuroslam_vo) (default off)
//     --icp-method NAME  point | plane                           (default plane)
//     --slam             backend thread: local BA + loop closure
//     --ba-window N      (default 8)   --no-loops   --vocab FILE
//     --capture-queue N  capture queue capacity (drop-oldest)    (default 2)
//     --out FILE         trajectory (TUM format)
//     --map FILE         keyframe point-cloud map (.ply / .pcd)

#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "app_support.hpp"
#include "backend/slam_backend.hpp"
#include "depth/neural_depth.hpp"
#include "features/matcher.hpp"
#include "features/orb.hpp"
#include "features/superpoint.hpp"
#include "io/calibration.hpp"
#include "io/tum_dataset.hpp"
#include "odometry/rgbd_odometry.hpp"
#include "runtime/frame_sources.hpp"
#include "runtime/pipeline.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <timeapi.h>
#pragma comment(lib, "winmm.lib")
#endif

namespace fs = std::filesystem;
using namespace neuroslam;
using app::printStage;

namespace {

constexpr double kMapVoxelM = 0.01;

struct Options {
  std::string source;
  fs::path calibration;
  double fps = 30.0;
  double duration_s = -1.0;  // unset
  bool pingpong = false;
  bool pacing = true;
  std::string features = "orb";
  std::string matcher = "ratio";
  std::string backend_matcher;  // empty = matcher
  int max_features = 1000;
  std::string depth = "sensor";
  Device device = Device::DirectML;
  fs::path models = "models";
  std::string depth_model = "da2-s";
  int depth_height = 392;
  double depth_edge = 0.0;
  double depth_align = 0.0;
  std::string icp = "off";
  std::string icp_method = "plane";
  bool slam = false;
  int ba_window = 8;
  bool loops = true;
  fs::path vocabulary;
  std::size_t capture_queue = 2;
  fs::path trajectory;
  fs::path map;
};

Options parseArgs(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
      return argv[++i];
    };
    if (arg == "--source") o.source = value();
    else if (arg == "--calib") o.calibration = value();
    else if (arg == "--fps") o.fps = std::stod(value());
    else if (arg == "--duration") o.duration_s = std::stod(value());
    else if (arg == "--pingpong") o.pingpong = true;
    else if (arg == "--no-pacing") o.pacing = false;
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
    else if (arg == "--icp") o.icp = value();
    else if (arg == "--icp-method") o.icp_method = value();
    else if (arg == "--slam") o.slam = true;
    else if (arg == "--ba-window") o.ba_window = std::stoi(value());
    else if (arg == "--no-loops") o.loops = false;
    else if (arg == "--vocab") o.vocabulary = value();
    else if (arg == "--capture-queue") o.capture_queue = static_cast<std::size_t>(std::stoul(value()));
    else if (arg == "--out") o.trajectory = value();
    else if (arg == "--map") o.map = value();
    else throw std::invalid_argument("unknown option " + arg);
  }
  if (o.source.rfind("tum:", 0) != 0 && o.source.rfind("camera:", 0) != 0) {
    throw std::invalid_argument("--source tum:DIR | camera:N");
  }
  if (o.features != "orb" && o.features != "superpoint") throw std::invalid_argument("--features: orb | superpoint");
  if (o.depth != "sensor" && o.depth != "neural") throw std::invalid_argument("--depth: sensor | neural");
  if (o.max_features < 1) throw std::invalid_argument("--max-features must be positive");
  if (o.depth_align < 0.0 || o.depth_align > 1.0) throw std::invalid_argument("--depth-align: 0..1");
  if (depthModel(o.depth_model).output != DepthOutput::MetricDepth) {
    throw std::invalid_argument("--depth-model " + o.depth_model +
                                " predicts relative depth; tracking needs a metric model (da2-s, da2-b)");
  }
  if (o.icp != "off" && o.icp != "refine" && o.icp != "only") throw std::invalid_argument("--icp: off | refine | only");
  if (o.icp_method != "point" && o.icp_method != "plane") throw std::invalid_argument("--icp-method: point | plane");
  if (o.icp == "only" && o.matcher != "ratio") {
    throw std::invalid_argument("--icp only tracks without feature matching: drop --matcher");
  }
  if (o.icp == "only" && o.depth_align > 0.0) {
    throw std::invalid_argument("--depth-align needs PnP inliers, which --icp only does not have");
  }
  if (o.backend_matcher.empty()) o.backend_matcher = o.matcher;
  for (const auto& m : {o.matcher, o.backend_matcher}) {
    if (m != "ratio" && m != "lightglue") throw std::invalid_argument("--matcher: ratio | lightglue");
    if (m == "lightglue" && o.features != "superpoint")
      throw std::invalid_argument("LightGlue matches SuperPoint features: add --features superpoint");
  }
  if (o.vocabulary.empty()) o.vocabulary = o.models / ("vocab_" + o.features + ".bin");
  return o;
}

int run(const Options& opt) {
  // Source and camera model.
  const bool live = opt.source.rfind("camera:", 0) == 0;
  std::optional<TumReplaySource> replay;
  std::optional<CameraSource> camera_source;
  std::function<std::optional<RgbdFrame>()> capture;
  CameraIntrinsics camera;
  cv::Size image_size;
  fs::path sequence_dir;
  if (live) {
    if (opt.calibration.empty()) throw std::invalid_argument("camera input needs --calib");
    if (opt.depth != "neural") throw std::invalid_argument("camera input has no depth: use --depth neural");
    const CameraCalibration calib = loadCameraCalibration(opt.calibration);
    camera = calib.intrinsics;
    image_size = calib.image_size;
    CameraOptions co;
    co.index = std::stoi(opt.source.substr(7));
    co.size = image_size;
    co.fps = opt.fps;
    co.duration_s = opt.duration_s < 0 ? 30.0 : opt.duration_s;
    camera_source.emplace(co);
    std::printf("Source    camera %d, %dx%d, driver reports %.1f FPS, %.0f s\n", co.index, image_size.width,
                image_size.height, camera_source->reportedFps(), co.duration_s);
    capture = [&] { return camera_source->next(); };
  } else {
    sequence_dir = opt.source.substr(4);
    TumSequence sequence = openTumSequence(sequence_dir);
    camera = opt.calibration.empty() ? sequence.camera : loadCameraCalibration(opt.calibration).intrinsics;
    image_size = loadFrame(sequence, 0).color.size();
    ReplayOptions ro;
    ro.fps = opt.fps;
    ro.realtime = opt.pacing;
    ro.pingpong = opt.pingpong;
    ro.duration_s = opt.duration_s < 0 ? 0.0 : opt.duration_s;
    std::printf("Source    %s (%zu frames), %s at %.0f FPS%s, %s\n", sequence_dir.filename().string().c_str(),
                sequence.frames.size(), opt.pacing ? "paced" : "unpaced", opt.fps, opt.pingpong ? ", pingpong" : "",
                ro.duration_s > 0 ? (std::to_string(static_cast<int>(ro.duration_s)) + " s").c_str() : "one pass");
    replay.emplace(std::move(sequence), ro);
    capture = [&] { return replay->next(); };
  }
  std::printf("Config    features=%s max-features=%d matcher=%s depth=%s device=%s depth-align=%.2f icp=%s/%s "
              "backend=%s capture-queue=%zu\n",
              opt.features.c_str(), opt.max_features, opt.matcher.c_str(), opt.depth.c_str(), deviceName(opt.device),
              opt.depth_align, opt.icp.c_str(), opt.icp_method.c_str(), !opt.slam ? "off" : opt.loops ? "ba+loops" : "ba",
              opt.capture_queue);

  // Perception (one thread): optional depth network, then features.
  std::optional<OrbExtractor> orb;
  std::optional<SuperPointExtractor> superpoint;
  std::optional<NeuralDepth> depth_net;
  if (opt.features == "orb") orb.emplace(opt.max_features);
  else superpoint.emplace(opt.models / "superpoint.onnx", opt.device, image_size, opt.max_features);
  if (opt.depth == "neural") {
    depth_net.emplace(opt.models, depthModel(opt.depth_model), opt.device, image_size, opt.depth_height);
  }

  // Tracking and the backend run on different threads, so each gets its own
  // LightGlue session (DirectML runs one call at a time per session).
  std::optional<LightGlueMatcher> track_lightglue, backend_lightglue;
  if (opt.matcher == "lightglue")
    track_lightglue.emplace(opt.models / kLightGlueModelFile, opt.device, image_size, 0.0f, opt.max_features);
  if (opt.slam && opt.backend_matcher == "lightglue")
    backend_lightglue.emplace(opt.models / kLightGlueModelFile, opt.device, image_size, 0.0f, opt.max_features);

  OdometryParams odometry_params;
  odometry_params.depth_edge_threshold = opt.depth_edge;
  odometry_params.depth_scale_alignment = opt.depth_align;
  odometry_params.icp_mode = opt.icp == "refine" ? IcpMode::Refine : opt.icp == "only" ? IcpMode::Only : IcpMode::Off;
  odometry_params.icp.method = opt.icp_method == "point" ? IcpMethod::PointToPoint : IcpMethod::PointToPlane;
  if (opt.icp == "only") odometry_params.icp.max_correspondence_m = 0.10;  // as neuroslam_vo
  RgbdOdometry odometry(camera, odometry_params, track_lightglue ? &*track_lightglue : nullptr);

  std::optional<Vocabulary> vocabulary;
  std::optional<SlamBackend> backend;
  if (opt.slam) {
    if (opt.loops) vocabulary = app::loadVocabulary(opt.vocabulary);
    BackendParams params;
    params.ba_window = opt.ba_window;
    params.loop_closure = opt.loops;
    backend.emplace(camera, vocabulary ? &*vocabulary : nullptr, params,
                    backend_lightglue ? &*backend_lightglue : nullptr);
  }
  app::KeyframeClouds clouds;

  PipelineStages stages;
  stages.capture = capture;
  stages.perceive = [&](RgbdFrame& frame) {
    if (depth_net) frame.depth = depth_net->predict(frame.color);
    return orb ? orb->extract(frame.gray) : superpoint->extract(frame.gray);
  };
  stages.track = [&](const RgbdFrame& frame, const Features& features) { return odometry.track(frame, features); };
  if (backend || !opt.map.empty()) {
    stages.keyframe = [&](const RgbdFrame& frame, const Features& features, const TrackResult& result) {
      // Same depth as the odometry's keyframe, i.e. with its scale correction.
      const cv::Mat depth = result.depth_scale == 1.0 ? frame.depth : cv::Mat(frame.depth * result.depth_scale);
      if (backend) {
        backend->addKeyframe({frame.id, frame.timestamp, features, depth, result.reference_id, result.T_ref_cam});
      }
      if (!opt.map.empty()) clouds.add(frame.id, frame.color, depth, camera, result.T_world_cam);
    };
  }
  PipelineConfig config;
  config.capture_capacity = opt.capture_queue;

  const PipelineReport report = runPipeline(stages, config);

  // Report.
  const std::size_t tracked = report.frames.size();
  const std::size_t dropped = report.capture_queue.dropped;
  std::size_t lost = 0, keyframes = 0;
  for (const auto& f : report.frames) {
    lost += f.result.status == TrackStatus::Lost;
    keyframes += f.result.is_keyframe;
  }
  // Rates over the stream (first to last frame), so source start-up does not count.
  const double stream_s = report.stream_s > 0 ? report.stream_s : report.wall_s;
  std::printf("Runtime   %.1f s wall, %.1f s stream; captured %zu frames (%.2f FPS), tracked %zu (%.2f FPS)\n",
              report.wall_s, stream_s, report.captured, (report.captured - 1) / stream_s, tracked,
              (tracked - 1) / stream_s);
  std::printf("Drops     %zu of %zu captured frames (%.2f%%) dropped at the capture queue\n", dropped, report.captured,
              report.captured ? 100.0 * dropped / report.captured : 0.0);
  std::printf("Queues    max depth: capture %zu/%zu, perception %zu/%zu, keyframes %zu/%zu\n",
              report.capture_queue.max_depth, report.capture_queue.capacity, report.perception_queue.max_depth,
              report.perception_queue.capacity, report.keyframe_queue.max_depth, report.keyframe_queue.capacity);
  std::printf("Tracking  %zu lost, %zu keyframes", lost, keyframes);
  if (backend) std::printf(", %zu loop closures", backend->loopClosures().size());
  std::printf("\nLatency (wall clock)\n");
  printStage("capture", report.capture_ms);
  printStage("perceive", report.perceive_ms);
  printStage("track", report.track_ms);
  printStage("keyframe (per kf)", report.keyframe_ms);
  if (backend) {
    printStage("  window match", backend->timing().window_matching_ms);
    printStage("  bundle adjust", backend->timing().bundle_adjustment_ms);
    printStage("  loop detect", backend->timing().loop_detection_ms);
    printStage("  pose graph", backend->timing().pose_graph_ms);
  }
  printStage("end-to-end", report.end_to_end_ms);
  std::printf("  end-to-end max %.2f ms (capture -> pose)\n", report.end_to_end_ms.percentile(100));

  Trajectory odometry_trajectory, final_trajectory;
  std::unordered_map<std::uint64_t, double> timestamp_of;
  for (const auto& f : report.frames) {
    odometry_trajectory.push_back({f.timestamp, f.result.T_world_cam});
    final_trajectory.push_back({f.timestamp, backend ? backend->correctedPose(f.id, f.result) : f.result.T_world_cam});
    timestamp_of[f.id] = f.timestamp;
  }
  if (!opt.trajectory.empty()) {
    std::ofstream out(opt.trajectory);
    if (!out) throw std::runtime_error("cannot write " + opt.trajectory.string());
    writeTumTrajectory(out, final_trajectory);
    std::printf("Trajectory written to %s\n", opt.trajectory.string().c_str());
  }
  if (!opt.map.empty()) app::finishMap(opt.map, clouds.assemble(backend ? &*backend : nullptr), kMapVoxelM);

  // Accuracy only makes sense for a single replay pass (pingpong repeats timestamps).
  if (!live && !opt.pingpong) {
    if (const auto groundtruth = app::loadGroundtruth(sequence_dir)) {
      if (backend) {
        app::printAccuracy("odometry only", odometry_trajectory, *groundtruth);
        app::printAccuracy("with backend", final_trajectory, *groundtruth);
        app::printLoopCheck(backend->loopClosures(), timestamp_of, *groundtruth);
      } else {
        app::printAccuracy("odometry", final_trajectory, *groundtruth);
      }
    }
  }
  return 0;
}

}  // namespace

/// Windows sleeps in 15.6 ms ticks by default, which would make 30 FPS replay
/// pacing jitter by half a frame. Ask for 1 ms ticks while the app runs.
struct TimerResolution {
#ifdef _WIN32
  TimerResolution() { timeBeginPeriod(1); }
  ~TimerResolution() { timeEndPeriod(1); }
#endif
};

int main(int argc, char** argv) {
  const TimerResolution timer_resolution;
  try {
    return run(parseArgs(argc, argv));
  } catch (const std::invalid_argument& e) {
    std::cerr << "error: " << e.what()
              << "\nusage: neuroslam_run --source tum:DIR|camera:N [--calib FILE] [--fps F] [--duration S]"
              << " [--pingpong] [--no-pacing] [--features orb|superpoint] [--matcher ratio|lightglue]"
              << " [--backend-matcher ratio|lightglue] [--max-features N] [--depth sensor|neural] [--device cpu|dml] [--threads N]"
              << " [--models DIR] [--depth-model NAME] [--depth-height N] [--depth-edge R] [--depth-align A] [--slam] [--ba-window N] [--no-loops]"
              << " [--icp off|refine|only] [--icp-method point|plane]"
              << " [--vocab FILE] [--capture-queue N] [--out FILE] [--map FILE]\n";
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
