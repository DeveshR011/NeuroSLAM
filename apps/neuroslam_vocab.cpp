// neuroslam_vocab — trains the bag-of-words vocabulary used for loop closure.
//
//   neuroslam_vocab <tum_sequence_dir> --out FILE [options]
//     --features NAME   orb | superpoint | disk          (default orb)
//     --every N         use every N-th frame             (default 5)
//     --branching K     tree branching factor            (default 10)
//     --levels L        tree depth                       (default 4)
//     --device NAME     cpu | dml | cuda, for SuperPoint, DISK (default: the build's GPU)
//     --models DIR      ONNX model directory             (default models)
//
// Train on a different sequence than the ones you evaluate loop closure on.

#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/bow.hpp"
#include "core/latency.hpp"
#include "features/orb.hpp"
#include "features/disk.hpp"
#include "features/superpoint.hpp"
#include "io/tum_dataset.hpp"

namespace fs = std::filesystem;
using namespace neuroslam;

namespace {

constexpr int kMaxFeatures = 1000;

struct Options {
  fs::path sequence;
  fs::path out;
  fs::path models = "models";
  std::string features = "orb";
  Device device = gpuDevice();
  int every = 5;
  VocabularyParams vocab;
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
    if (arg == "--out") o.out = value();
    else if (arg == "--features") o.features = value();
    else if (arg == "--every") o.every = std::stoi(value());
    else if (arg == "--branching") o.vocab.branching = std::stoi(value());
    else if (arg == "--levels") o.vocab.depth = std::stoi(value());
    else if (arg == "--device") o.device = parseDevice(value());
    else if (arg == "--models") o.models = value();
    else throw std::invalid_argument("unknown option " + arg);
  }
  if (o.out.empty()) throw std::invalid_argument("--out is required");
  if (o.features != "orb" && o.features != "superpoint" && o.features != "disk")
    throw std::invalid_argument("--features: orb | superpoint | disk");
  if (o.every < 1) throw std::invalid_argument("--every must be >= 1");
  return o;
}

int run(const Options& opt) {
  const TumSequence sequence = openTumSequence(opt.sequence);
  const cv::Size image_size = loadFrame(sequence, 0).color.size();
  std::optional<OrbExtractor> orb;
  std::optional<SuperPointExtractor> superpoint;
  std::optional<DiskExtractor> disk;
  if (opt.features == "orb") orb.emplace(kMaxFeatures);
  else if (opt.features == "superpoint")
    superpoint.emplace(opt.models / "superpoint.onnx", opt.device, image_size, kMaxFeatures);
  else disk.emplace(opt.models / "disk.onnx", opt.device, image_size, kMaxFeatures);

  const Stopwatch extract_timer;
  std::vector<cv::Mat> descriptors;
  std::size_t total = 0;
  for (std::size_t i = 0; i < sequence.frames.size(); i += static_cast<std::size_t>(opt.every)) {
    const RgbdFrame frame = loadFrame(sequence, i);
    const Features f =
        orb ? orb->extract(frame.gray) : superpoint ? superpoint->extract(frame.gray) : disk->extract(frame.color);
    total += static_cast<std::size_t>(f.descriptors.rows);
    descriptors.push_back(f.descriptors);
  }
  std::printf("Extracted %zu %s descriptors from %zu images in %.1f s\n", total, opt.features.c_str(),
              descriptors.size(), extract_timer.elapsedMs() / 1000.0);

  const Stopwatch train_timer;
  const Vocabulary vocab = Vocabulary::train(descriptors, opt.vocab);
  std::printf("Trained %d words (k=%d, L=%d) in %.1f s\n", vocab.wordCount(), opt.vocab.branching, opt.vocab.depth,
              train_timer.elapsedMs() / 1000.0);

  std::ofstream out(opt.out, std::ios::binary);
  if (!out) throw std::runtime_error("cannot write " + opt.out.string());
  vocab.save(out);
  std::printf("Vocabulary written to %s\n", opt.out.string().c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(parseArgs(argc, argv));
  } catch (const std::invalid_argument& e) {
    std::cerr << "error: " << e.what() << "\nusage: neuroslam_vocab <tum_sequence_dir> --out FILE"
              << " [--features orb|superpoint|disk] [--every N] [--branching K] [--levels L] [--device cpu|dml|cuda]"
              << " [--models DIR]\n";
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
