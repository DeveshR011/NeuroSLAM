// neuroslam_bench — inference latency of the ONNX models, CPU vs DirectML.
//
//   neuroslam_bench <tum_sequence_dir> [--models DIR] [--iterations N] [--only NAME,...]
//
// Models: superpoint, lightglue (static 1000-keypoint session, as the apps use
// it), lightglue-dyn (dynamic shapes), depth-v2-s. LightGlue matches the first
// frame with frame 10, with the SuperPoint keypoints of each (at most 1000).
//
// Runs every model/device/input-size combination on the sequence's first
// frame: 5 untimed warm-up calls, then N timed calls (default 50). Reports the
// preprocess / inference / postprocess split separately, since the total hides
// where time goes.

#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>

#include "core/latency.hpp"
#include "depth/neural_depth.hpp"
#include "features/matcher.hpp"
#include "features/superpoint.hpp"
#include "io/tum_dataset.hpp"

namespace fs = std::filesystem;
using namespace neuroslam;

namespace {

void bench(const char* model, const char* device, cv::Size input, int iterations,
           const std::function<InferenceTiming()>& call) {
  for (int i = 0; i < 5; ++i) call();
  LatencyStats pre, inf, post;
  for (int i = 0; i < iterations; ++i) {
    const InferenceTiming t = call();
    pre.add(t.preprocess_ms);
    inf.add(t.inference_ms);
    post.add(t.postprocess_ms);
  }
  std::printf("%-13s %-4s %4dx%-4d  %8.2f  %8.2f %8.2f  %8.2f\n", model, device, input.width, input.height,
              pre.percentile(50), inf.percentile(50), inf.percentile(95), post.percentile(50));
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) throw std::invalid_argument("missing sequence directory");
    fs::path models = "models";
    int iterations = 50;
    std::string only;  // comma-separated model names; empty = all
    for (int i = 2; i < argc; ++i) {
      const std::string arg = argv[i];
      if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
      if (arg == "--models") models = argv[++i];
      else if (arg == "--iterations") iterations = std::stoi(argv[++i]);
      else if (arg == "--only") only = "," + std::string(argv[++i]) + ",";
      else throw std::invalid_argument("unknown option " + arg);
    }
    const auto wanted = [&](const std::string& name) { return only.empty() || only.find("," + name + ",") != std::string::npos; };

    const TumSequence sequence = openTumSequence(argv[1]);
    const RgbdFrame frame = loadFrame(sequence, 0);
    const RgbdFrame later = loadFrame(sequence, 10);  // a realistic pair for the matcher
    const fs::path lightglue_model = models / kLightGlueModelFile;
    std::printf("%-13s %-4s %-9s  %8s  %8s %8s  %8s   (ms; %d iterations)\n", "model", "dev", "input", "pre p50",
                "inf p50", "inf p95", "post p50", iterations);
    for (const Device device : {Device::Cpu, Device::DirectML}) {
      SuperPointExtractor superpoint(models / "superpoint.onnx", device, frame.gray.size());
      if (wanted("superpoint")) {
        bench("superpoint", deviceName(device), frame.gray.size(), iterations, [&] {
          superpoint.extract(frame.gray);
          return superpoint.lastTiming();
        });
      }
      if (fs::exists(lightglue_model)) {
        // Input = keypoints per image (the "size" column), at most 1000 each as in tracking.
        const Features a = superpoint.extract(frame.gray), b = superpoint.extract(later.gray);
        const auto pa = keypointPositions(a.keypoints), pb = keypointPositions(b.keypoints);
        // "lightglue" = the static 1000-keypoint session the apps use; "lightglue-dyn" = dynamic shapes.
        for (const int pinned : {1000, 0}) {
          if (!wanted(pinned ? "lightglue" : "lightglue-dyn")) continue;
          LightGlueMatcher lightglue(lightglue_model, device, frame.gray.size(), 0.0f, pinned);
          bench(pinned ? "lightglue" : "lightglue-dyn", deviceName(device),
                {static_cast<int>(pa.size()), static_cast<int>(pb.size())}, iterations, [&] {
                  lightglue.match({pa, a.descriptors}, {pb, b.descriptors});
                  return lightglue.lastTiming();
                });
        }
      }
      for (const int height : {392, 518}) {
        if (!wanted("depth-v2-s")) break;
        NeuralDepth depth(models / "depth_anything_v2_vits_indoor_dynamic.onnx", device, frame.color.size(), height);
        bench("depth-v2-s", deviceName(device), depth.inputSize(), iterations, [&] {
          depth.predict(frame.color);
          return depth.lastTiming();
        });
      }
    }
    return 0;
  } catch (const std::invalid_argument& e) {
    std::cerr << "error: " << e.what()
              << "\nusage: neuroslam_bench <tum_sequence_dir> [--models DIR] [--iterations N]"
              << " [--only superpoint,lightglue,lightglue-dyn,depth-v2-s]\n";
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
