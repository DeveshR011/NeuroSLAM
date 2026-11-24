// neuroslam_bench — inference latency and memory of the ONNX models, CPU vs
// DirectML and FP32 / FP16 / INT8; with --depth-eval, the depth models'
// accuracy over a sequence.
//
//   neuroslam_bench <tum_sequence_dir> [--models DIR] [--iterations N] [--only NAME,...] [--devices cpu,dml,cuda]
//                   [--threads N]
//   neuroslam_bench <tum_sequence_dir> --depth-eval FILE.json [--depth-models NAME,...] [--device cpu|dml|cuda]
//                   [--stride N] [--models DIR]
//
// Latency (default): superpoint, superpoint-fp16, superpoint-int8, disk, lightglue
// (static session pinned to the keypoint cap, as the apps use it; caps 1000,
// 512 and 256), lightglue-dyn (dynamic shapes, cap 1000), depth-v2-s
// (518x392 and 686x518), depth-v2-s-fp16, depth-v2-s-int8, depth-v2-b and
// midas-s. LightGlue matches the first frame with frame 10, with the
// SuperPoint keypoints of each (at most the cap). Every model/device/input
// combination runs on the sequence's first frame: 5 untimed warm-up calls,
// then N timed calls (default 50). The preprocess / inference / postprocess
// split is reported separately, since the total hides where time goes. "ram"
// and "gpu" are the growth of this process's working set and video memory
// from before the model was loaded to after the timed calls; run one model
// per process for clean numbers. A model a device cannot run is reported as
// unsupported. --threads N sets ONNX Runtime's CPU threads per operator
// (default 0: one per physical core).
//
// --depth-eval: each depth model (default da2-s,da2-b,midas-s; names as in
// --depth-model) predicts every N-th frame (default 10) and is scored against
// the Kinect three ways: raw (metric models), median-scaled per frame (metric
// models) and with a per-frame least-squares scale and shift in inverse depth
// (every model; the protocol for relative models such as MiDaS). Results,
// inference latency and memory go to FILE.json.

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
#include <vector>

#include "app_support.hpp"
#include "core/latency.hpp"
#include "depth/neural_depth.hpp"
#include "eval/depth_metrics.hpp"
#include "features/matcher.hpp"
#include "features/disk.hpp"
#include "features/superpoint.hpp"
#include "io/tum_dataset.hpp"
#include "resource_usage.hpp"

namespace fs = std::filesystem;
using namespace neuroslam;

namespace {

std::string memoryDelta(std::optional<double> before, std::optional<double> after) {
  if (!before || !after) return "-";
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%.0f", *after - *before);
  return buffer;
}

void bench(const char* model, Device device, cv::Size input, int iterations, const app::ResourceUsage& before,
           const std::function<InferenceTiming()>& call) {
  for (int i = 0; i < 5; ++i) call();
  LatencyStats pre, inf, post;
  for (int i = 0; i < iterations; ++i) {
    const InferenceTiming t = call();
    pre.add(t.preprocess_ms);
    inf.add(t.inference_ms);
    post.add(t.postprocess_ms);
  }
  const app::ResourceUsage after = app::sampleResourceUsage();
  std::printf("%-15s %-4s %4dx%-4d  %8.2f  %8.2f %8.2f  %8.2f  %6s %6s\n", model, deviceName(device), input.width,
              input.height, pre.percentile(50), inf.percentile(50), inf.percentile(95), post.percentile(50),
              memoryDelta(before.working_set_mb, after.working_set_mb).c_str(),
              memoryDelta(before.gpu_memory_mb, after.gpu_memory_mb).c_str());
}

void unsupported(const char* model, Device device, const Ort::Exception& e) {
  std::string why = e.what();
  if (const auto eol = why.find('\n'); eol != std::string::npos) why.resize(eol);
  if (why.size() > 140) why = why.substr(0, 140) + "...";
  std::printf("%-15s %-4s unsupported: %s\n", model, deviceName(device), why.c_str());
}

/// Mean depth error of one alignment protocol over the evaluated frames.
struct ProtocolScore {
  double abs_rel = 0.0, rmse = 0.0, delta1 = 0.0;
  std::vector<double> scales;
  void add(const DepthMetrics& m) {
    abs_rel += m.abs_rel;
    rmse += m.rmse_m;
    delta1 += m.delta1;
    scales.push_back(m.scale);
  }
  app::JsonObject json() const {
    app::JsonObject j;
    const double n = static_cast<double>(scales.size());
    if (n == 0) return j;
    j.add("abs_rel", abs_rel / n).add("rmse_m", rmse / n).add("delta1", delta1 / n);
    double mean = 0.0, var = 0.0;
    for (const double s : scales) mean += s;
    mean /= n;
    for (const double s : scales) var += (s - mean) * (s - mean);
    return j.add("scale_mean", mean).add("scale_cv", std::sqrt(var / n) / mean);
  }
};

int depthEval(const TumSequence& sequence, const fs::path& models, const fs::path& out, const std::string& names,
              Device device, int stride) {
  app::JsonObject results;
  const RgbdFrame first = loadFrame(sequence, 0);
  std::printf("%-11s %-4s %-9s %6s  %-23s %-23s %-23s %8s %8s %6s %6s\n", "model", "dev", "input", "frames",
              "raw AbsRel / d1", "median AbsRel / d1", "affine AbsRel / d1", "inf p50", "inf p95", "ram", "gpu");
  std::size_t begin = 0;
  while (begin < names.size()) {
    std::size_t end = names.find(',', begin);
    if (end == std::string::npos) end = names.size();
    const DepthModelSpec& spec = depthModel(names.substr(begin, end - begin));
    begin = end + 1;

    const app::ResourceUsage before = app::sampleResourceUsage();
    NeuralDepth net(models, spec, device, first.color.size());
    for (int i = 0; i < 3; ++i) net.predict(first.color);  // warm-up
    const bool metric = spec.output == DepthOutput::MetricDepth;
    ProtocolScore raw, median, affine;
    LatencyStats inference;
    for (std::size_t i = 0; i < sequence.frames.size(); i += static_cast<std::size_t>(stride)) {
      const RgbdFrame frame = loadFrame(sequence, i);
      const cv::Mat prediction = net.predict(frame.color);
      inference.add(net.lastTiming().inference_ms);
      if (metric) {
        raw.add(computeDepthMetrics(prediction, frame.depth, false));
        median.add(computeDepthMetrics(prediction, frame.depth, true));
      }
      InverseDepthFit fit;
      const cv::Mat aligned = alignInverseDepth(metric ? inverseDepth(prediction) : prediction, frame.depth, &fit);
      DepthMetrics m = computeDepthMetrics(aligned, frame.depth, false);
      m.scale = fit.scale;
      affine.add(m);
    }
    const app::ResourceUsage after = app::sampleResourceUsage();

    const double n = static_cast<double>(affine.scales.size());
    auto cell = [&](const ProtocolScore& s) {
      char buffer[32];
      if (s.scales.empty()) return std::string("-");
      std::snprintf(buffer, sizeof(buffer), "%.3f / %.3f", s.abs_rel / n, s.delta1 / n);
      return std::string(buffer);
    };
    const cv::Size input = net.inputSize();
    std::printf("%-11s %-4s %4dx%-4d %6.0f  %-23s %-23s %-23s %8.2f %8.2f %6s %6s\n", spec.name.c_str(),
                deviceName(device), input.width, input.height, n, cell(raw).c_str(), cell(median).c_str(),
                cell(affine).c_str(), inference.percentile(50), inference.percentile(95),
                memoryDelta(before.working_set_mb, after.working_set_mb).c_str(),
                memoryDelta(before.gpu_memory_mb, after.gpu_memory_mb).c_str());

    app::JsonObject j;
    j.add("output", metric ? "metric" : "relative inverse").add("file", spec.file);
    j.add("input", std::to_string(input.width) + "x" + std::to_string(input.height)).add("frames", n);
    if (metric) j.add("raw", raw.json()).add("median", median.json());
    j.add("affine", affine.json()).add("inference_ms", app::latencyJson(inference));
    j.add("ram_mb", after.working_set_mb - before.working_set_mb);
    j.add("peak_working_set_mb", after.peak_working_set_mb);
    if (before.gpu_memory_mb && after.gpu_memory_mb) j.add("gpu_mb", *after.gpu_memory_mb - *before.gpu_memory_mb);
    results.add(spec.name, j);
  }

  app::JsonObject root;
  root.add("sequence", sequence.root.filename().string()).add("device", deviceName(device));
  root.add("stride", static_cast<double>(stride)).add("models", results);
  std::ofstream file(out);
  if (!file) throw std::runtime_error("cannot write " + out.string());
  file << root.str() << '\n';
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) throw std::invalid_argument("missing sequence directory");
    fs::path models = "models";
    fs::path depth_eval;
    std::string depth_models = "da2-s,da2-b,midas-s";
    Device eval_device = gpuDevice();
    int stride = 10;
    int iterations = 50;
    std::string only;  // comma-separated model names; empty = all
    std::string devices = ",cpu,dml,cuda,";  // those in this build
    for (int i = 2; i < argc; ++i) {
      const std::string arg = argv[i];
      if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
      if (arg == "--models") models = argv[++i];
      else if (arg == "--iterations") iterations = std::stoi(argv[++i]);
      else if (arg == "--only") only = "," + std::string(argv[++i]) + ",";
      else if (arg == "--devices") devices = "," + std::string(argv[++i]) + ",";
      else if (arg == "--depth-eval") depth_eval = argv[++i];
      else if (arg == "--depth-models") depth_models = argv[++i];
      else if (arg == "--device") eval_device = parseDevice(argv[++i]);
      else if (arg == "--stride") stride = std::stoi(argv[++i]);
      else if (arg == "--threads") setInferenceThreads(std::stoi(argv[++i]));
      else throw std::invalid_argument("unknown option " + arg);
    }
    if (stride < 1 || iterations < 1) throw std::invalid_argument("--stride and --iterations must be positive");
    const auto wanted = [&](const std::string& name) { return only.empty() || only.find("," + name + ",") != std::string::npos; };

    const TumSequence sequence = openTumSequence(argv[1]);
    if (!depth_eval.empty()) return depthEval(sequence, models, depth_eval, depth_models, eval_device, stride);

    const RgbdFrame frame = loadFrame(sequence, 0);
    const RgbdFrame later = loadFrame(sequence, 10);  // a realistic pair for the matcher
    const fs::path lightglue_model = models / kLightGlueModelFile;
    std::printf("%-15s %-4s %-9s  %8s  %8s %8s  %8s  %6s %6s   (ms, MB; %d iterations)\n", "model", "dev", "input",
                "pre p50", "inf p50", "inf p95", "post p50", "ram", "gpu", iterations);
    std::printf("cpu threads per operator: %d (0 = ONNX Runtime default)\n", inferenceThreads());
    for (const Device device : {Device::Cpu, Device::DirectML, Device::Cuda}) {
      if (!deviceInBuild(device)) continue;
      if (devices.find(std::string(",") + deviceName(device) + ",") == std::string::npos) continue;
      for (const auto& [name, file] : {std::pair{"superpoint", "superpoint.onnx"},
                                       std::pair{"superpoint-fp16", "superpoint_fp16.onnx"},
                                       std::pair{"superpoint-int8", "superpoint_int8.onnx"}}) {
        if (!wanted(name) || !fs::exists(models / file)) continue;
        const app::ResourceUsage before = app::sampleResourceUsage();
        try {
          SuperPointExtractor superpoint(models / file, device, frame.gray.size());
          bench(name, device, frame.gray.size(), iterations, before, [&] {
            superpoint.extract(frame.gray);
            return superpoint.lastTiming();
          });
        } catch (const Ort::Exception& e) {
          unsupported(name, device, e);
        }
      }
      if (wanted("disk") && fs::exists(models / "disk.onnx")) {
        const app::ResourceUsage before = app::sampleResourceUsage();
        try {
          DiskExtractor disk(models / "disk.onnx", device, frame.color.size());
          bench("disk", device, frame.color.size(), iterations, before, [&] {
            disk.extract(frame.color);
            return disk.lastTiming();
          });
        } catch (const Ort::Exception& e) {
          unsupported("disk", device, e);
        }
      }
      if (fs::exists(lightglue_model) && (wanted("lightglue") || wanted("lightglue-dyn"))) {
        // Input = keypoints per image (the "size" column), at most the cap each, as in tracking with
        // --max-features. "lightglue" = the session the apps use, pinned to the cap; "lightglue-dyn" =
        // dynamic shapes (default cap only).
        for (const int cap : {1000, 512, 256}) {
          SuperPointExtractor capped(models / "superpoint.onnx", device, frame.gray.size(), cap);
          const Features a = capped.extract(frame.gray), b = capped.extract(later.gray);
          const auto pa = keypointPositions(a.keypoints), pb = keypointPositions(b.keypoints);
          for (const int pinned : {cap, 0}) {
            const char* name = pinned ? "lightglue" : "lightglue-dyn";
            if (!wanted(name) || (!pinned && cap != 1000)) continue;
            const app::ResourceUsage before = app::sampleResourceUsage();
            LightGlueMatcher lightglue(lightglue_model, device, frame.gray.size(), 0.0f, pinned);
            bench(name, device, {static_cast<int>(pa.size()), static_cast<int>(pb.size())}, iterations, before,
                  [&] {
                    lightglue.match({pa, a.descriptors}, {pb, b.descriptors});
                    return lightglue.lastTiming();
                  });
          }
        }
      }
      for (const auto& [name, model] : {std::pair{"depth-v2-s", "da2-s"}, std::pair{"depth-v2-s-fp16", "da2-s-fp16"},
                                        std::pair{"depth-v2-s-int8", "da2-s-int8"}, std::pair{"depth-v2-b", "da2-b"},
                                        std::pair{"midas-s", "midas-s"}}) {
        const DepthModelSpec& spec = depthModel(model);
        if (!wanted(name) || !fs::exists(models / spec.file)) continue;
        // The Phase 7 rows also measure the larger input; MiDaS has one fixed size.
        const std::vector<int> heights = std::string(name) == "depth-v2-s" ? std::vector<int>{392, 518}
                                                                            : std::vector<int>{392};
        for (const int height : heights) {
          const app::ResourceUsage before = app::sampleResourceUsage();
          try {
            NeuralDepth depth(models, spec, device, frame.color.size(), height);
            bench(name, device, depth.inputSize(), iterations, before, [&] {
              depth.predict(frame.color);
              return depth.lastTiming();
            });
          } catch (const Ort::Exception& e) {
            unsupported(name, device, e);
          }
        }
      }
    }
    return 0;
  } catch (const std::invalid_argument& e) {
    std::cerr << "error: " << e.what()
              << "\nusage: neuroslam_bench <tum_sequence_dir> [--models DIR] [--iterations N] [--only NAME,...]"
                 " [--devices cpu,dml,cuda]\n"
                 "       neuroslam_bench <tum_sequence_dir> --depth-eval FILE.json [--depth-models NAME,...]"
                 " [--device cpu|dml|cuda] [--stride N]\n";
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
