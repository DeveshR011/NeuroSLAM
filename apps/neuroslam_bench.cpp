// neuroslam_bench — inference latency of the ONNX models, CPU vs DirectML.
//
//   neuroslam_bench <tum_sequence_dir> [--models DIR] [--iterations N]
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
  std::printf("%-12s %-4s %4dx%-4d  %8.2f  %8.2f %8.2f  %8.2f\n", model, device, input.width, input.height,
              pre.percentile(50), inf.percentile(50), inf.percentile(95), post.percentile(50));
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) throw std::invalid_argument("missing sequence directory");
    fs::path models = "models";
    int iterations = 50;
    for (int i = 2; i < argc; ++i) {
      const std::string arg = argv[i];
      if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
      if (arg == "--models") models = argv[++i];
      else if (arg == "--iterations") iterations = std::stoi(argv[++i]);
      else throw std::invalid_argument("unknown option " + arg);
    }

    const RgbdFrame frame = loadFrame(openTumSequence(argv[1]), 0);
    std::printf("%-12s %-4s %-9s  %8s  %8s %8s  %8s   (ms; %d iterations)\n", "model", "dev", "input", "pre p50",
                "inf p50", "inf p95", "post p50", iterations);
    for (const Device device : {Device::Cpu, Device::DirectML}) {
      SuperPointExtractor superpoint(models / "superpoint.onnx", device, frame.gray.size());
      bench("superpoint", deviceName(device), frame.gray.size(), iterations, [&] {
        superpoint.extract(frame.gray);
        return superpoint.lastTiming();
      });
      for (const int height : {392, 518}) {
        NeuralDepth depth(models / "depth_anything_v2_vits_indoor_dynamic.onnx", device, frame.color.size(), height);
        bench("depth-v2-s", deviceName(device), depth.inputSize(), iterations, [&] {
          depth.predict(frame.color);
          return depth.lastTiming();
        });
      }
    }
    return 0;
  } catch (const std::invalid_argument& e) {
    std::cerr << "error: " << e.what() << "\nusage: neuroslam_bench <tum_sequence_dir> [--models DIR] [--iterations N]\n";
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
