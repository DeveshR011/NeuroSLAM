// Tests that need the ONNX models (scripts/fetch_deps.ps1) or the TUM fr1/xyz
// sequence. They are skipped, not failed, when those files are absent.
#include <filesystem>
#include <iostream>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <opencv2/imgproc.hpp>

#include "depth/neural_depth.hpp"
#include "eval/depth_metrics.hpp"
#include "features/matcher.hpp"
#include "features/superpoint.hpp"
#include "inference/onnx_model.hpp"
#include "io/tum_dataset.hpp"

using namespace neuroslam;

namespace {

const std::filesystem::path kModels = NEUROSLAM_MODELS_DIR;
const std::filesystem::path kSequence = std::filesystem::path(NEUROSLAM_DATA_DIR) / "rgbd_dataset_freiburg1_xyz";
const std::filesystem::path kDepthModel = kModels / "depth_anything_v2_vits_indoor_dynamic.onnx";
const std::filesystem::path kSuperPoint = kModels / "superpoint.onnx";
const std::filesystem::path kLightGlue = kModels / "superpoint_lightglue_fused_cpu.onnx";

#define SKIP_IF_MISSING(path) \
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "missing " << (path)

RgbdFrame firstTumFrame() { return loadFrame(openTumSequence(kSequence), 0); }

/// The first fr1/xyz image and a copy shifted by `shift` pixels, as SuperPoint features.
struct ShiftedPair {
  Features a, b;
  std::vector<cv::Point2f> pa, pb;
};
ShiftedPair shiftedPair(cv::Point2f shift) {
  const RgbdFrame frame = firstTumFrame();
  cv::Mat shifted;
  const cv::Matx23d M(1, 0, shift.x, 0, 1, shift.y);
  cv::warpAffine(frame.gray, shifted, M, frame.gray.size());
  SuperPointExtractor superpoint(kSuperPoint, Device::Cpu, frame.gray.size());
  ShiftedPair p{superpoint.extract(frame.gray), superpoint.extract(shifted), {}, {}};
  p.pa = keypointPositions(p.a.keypoints);
  p.pb = keypointPositions(p.b.keypoints);
  return p;
}

}  // namespace

TEST(OnnxModel, DescribesModelInputsAndOutputs) {
  for (const auto& path : {kSuperPoint, kDepthModel, kLightGlue}) {
    SKIP_IF_MISSING(path);
    const OnnxModel model(path, Device::Cpu);
    const std::string description = model.describe();
    std::cout << path.filename().string() << "\n" << description;
    EXPECT_NE(description.find("  in  "), std::string::npos);
    EXPECT_NE(description.find("  out "), std::string::npos);
  }
}

TEST(OnnxModel, RejectsMissingFileAndUnknownDevice) {
  EXPECT_THROW(OnnxModel(kModels / "does_not_exist.onnx", Device::Cpu), std::runtime_error);
  EXPECT_THROW(parseDevice("tpu"), std::invalid_argument);
  EXPECT_EQ(parseDevice("dml"), Device::DirectML);
}

TEST(NeuralDepth, InputSizeKeepsAspectInPatchMultiples) {
  EXPECT_EQ(depthNetworkInputSize({640, 480}, 392), cv::Size(518, 392));
  EXPECT_EQ(depthNetworkInputSize({640, 480}, 518), cv::Size(686, 518));
  EXPECT_THROW(depthNetworkInputSize({640, 480}, 400), std::invalid_argument);
}

TEST(NeuralDepth, PredictsPlausibleMetricDepthOnTumFrame) {
  SKIP_IF_MISSING(kDepthModel);
  SKIP_IF_MISSING(kSequence);
  const RgbdFrame frame = firstTumFrame();
  NeuralDepth net(kDepthModel, Device::Cpu, frame.color.size());
  EXPECT_THROW(net.predict(cv::Mat::zeros(240, 320, CV_8UC3)), std::invalid_argument);
  const cv::Mat depth = net.predict(frame.color);

  ASSERT_EQ(depth.size(), frame.color.size());
  ASSERT_EQ(depth.type(), CV_32F);
  const DepthMetrics m = computeDepthMetrics(depth, frame.depth, false);
  std::cout << "AbsRel " << m.abs_rel << "  RMSE " << m.rmse_m << "  d1 " << m.delta1 << '\n';
  EXPECT_GT(m.pixels, 100000u);
  EXPECT_LT(m.abs_rel, 0.5);  // loose: metric output, not just relative structure
}

TEST(NeuralDepth, DirectMLMatchesCpu) {
  SKIP_IF_MISSING(kDepthModel);
  SKIP_IF_MISSING(kSequence);
  const RgbdFrame frame = firstTumFrame();
  std::optional<NeuralDepth> gpu;
  try {
    gpu.emplace(kDepthModel, Device::DirectML, frame.color.size());
  } catch (const Ort::Exception& e) {
    GTEST_SKIP() << "DirectML unavailable: " << e.what();
  }
  NeuralDepth cpu(kDepthModel, Device::Cpu, frame.color.size());
  const cv::Mat a = cpu.predict(frame.color);
  const cv::Mat b = gpu->predict(frame.color);
  EXPECT_LT(cv::norm(a, b, cv::NORM_L1) / static_cast<double>(a.total()), 0.01);  // < 1 cm mean difference
}

TEST(NeuralDepth, RegistryNamesEveryModel) {
  EXPECT_EQ(depthModel("da2-s").file, kDepthModel.filename().string());
  EXPECT_EQ(depthModel("midas-s").output, DepthOutput::RelativeInverseDepth);
  EXPECT_EQ(depthModel("midas-s").fixed_input, cv::Size(256, 256));
  EXPECT_EQ(depthModel("da2-b").output, DepthOutput::MetricDepth);
  EXPECT_THROW(depthModel("zoedepth"), std::invalid_argument);
}

TEST(NeuralDepth, EveryDownloadedModelPredictsUsableDepth) {
  // Metric models must be roughly metric; MiDaS (relative inverse depth) must
  // be accurate after the scale-and-shift alignment used to evaluate it.
  SKIP_IF_MISSING(kSequence);
  const RgbdFrame frame = firstTumFrame();
  for (const DepthModelSpec& spec : depthModels()) {
    if (!std::filesystem::exists(kModels / spec.file)) continue;
    if (spec.name.ends_with("-fp16")) continue;  // a GPU model: ReducedPrecisionModelsStayCloseToFp32
    NeuralDepth net(kModels, spec, Device::Cpu, frame.color.size());
    const cv::Mat out = net.predict(frame.color);
    ASSERT_EQ(out.size(), frame.color.size()) << spec.name;
    EXPECT_EQ(net.output(), spec.output) << spec.name;
    const cv::Mat inverse = spec.output == DepthOutput::MetricDepth ? inverseDepth(out) : out;
    const DepthMetrics aligned = computeDepthMetrics(alignInverseDepth(inverse, frame.depth), frame.depth, false);
    std::cout << spec.name << ": aligned AbsRel " << aligned.abs_rel << "  d1 " << aligned.delta1 << '\n';
    EXPECT_LT(aligned.abs_rel, 0.25) << spec.name;
    if (spec.output == DepthOutput::MetricDepth) {
      EXPECT_LT(computeDepthMetrics(out, frame.depth, false).abs_rel, 0.7) << spec.name;
    }
  }
}

TEST(NeuralDepth, ReducedPrecisionModelsStayCloseToFp32) {
  // convert_models.py output: FP16 on the GPU and INT8 (dynamic) on the CPU,
  // each against FP32 on the same device.
  SKIP_IF_MISSING(kDepthModel);
  SKIP_IF_MISSING(kSequence);
  const RgbdFrame frame = firstTumFrame();
  for (const auto& [name, device] : {std::pair{"da2-s-fp16", Device::DirectML}, std::pair{"da2-s-int8", Device::Cpu}}) {
    const DepthModelSpec& spec = depthModel(name);
    if (!std::filesystem::exists(kModels / spec.file)) continue;
    std::optional<NeuralDepth> fp32, reduced;
    try {
      fp32.emplace(kModels, depthModel("da2-s"), device, frame.color.size());
      reduced.emplace(kModels, spec, device, frame.color.size());
    } catch (const Ort::Exception& e) {
      std::cout << name << " skipped: " << e.what() << '\n';
      continue;  // DirectML unavailable
    }
    const DepthMetrics m = computeDepthMetrics(reduced->predict(frame.color), fp32->predict(frame.color), false);
    std::cout << name << " vs FP32 on " << deviceName(device) << ": AbsRel " << m.abs_rel << '\n';
    EXPECT_LT(m.abs_rel, 0.10) << name;
  }
}

TEST(OnnxModel, OneCpuThreadChangesTheSpeedNotTheDepth) {
  EXPECT_THROW(setInferenceThreads(-1), std::invalid_argument);
  SKIP_IF_MISSING(kDepthModel);
  SKIP_IF_MISSING(kSequence);
  const RgbdFrame frame = firstTumFrame();
  NeuralDepth all_cores(kModels, depthModel("da2-s"), Device::Cpu, frame.color.size());
  setInferenceThreads(1);  // applies to sessions created from here on
  NeuralDepth one_thread(kModels, depthModel("da2-s"), Device::Cpu, frame.color.size());
  setInferenceThreads(0);
  EXPECT_EQ(inferenceThreads(), 0);
  const DepthMetrics m =
      computeDepthMetrics(one_thread.predict(frame.color), all_cores.predict(frame.color), false);
  EXPECT_LT(m.abs_rel, 1e-4);
}

TEST(SuperPoint, ExtractsBoundedUnitNormDescriptors) {
  SKIP_IF_MISSING(kSuperPoint);
  SKIP_IF_MISSING(kSequence);
  const RgbdFrame frame = firstTumFrame();
  SuperPointExtractor superpoint(kSuperPoint, Device::Cpu, frame.gray.size(), 500);
  const Features f = superpoint.extract(frame.gray);

  ASSERT_GT(f.keypoints.size(), 200u);
  EXPECT_LE(f.keypoints.size(), 500u);
  EXPECT_EQ(f.descriptors.rows, static_cast<int>(f.keypoints.size()));
  EXPECT_EQ(f.descriptors.cols, 256);
  EXPECT_EQ(f.descriptors.type(), CV_32F);
  for (int i = 0; i < f.descriptors.rows; i += 50) EXPECT_NEAR(cv::norm(f.descriptors.row(i)), 1.0, 1e-3);
  for (const auto& kp : f.keypoints) {
    EXPECT_GE(kp.pt.x, 0.f);
    EXPECT_LT(kp.pt.x, 640.f);
    EXPECT_GE(kp.pt.y, 0.f);
    EXPECT_LT(kp.pt.y, 480.f);
  }
  // Highest score first.
  EXPECT_GE(f.keypoints.front().response, f.keypoints.back().response);
}

TEST(LightGlue, MatchesAShiftedImageCorrectly) {
  SKIP_IF_MISSING(kSuperPoint);
  SKIP_IF_MISSING(kLightGlue);
  SKIP_IF_MISSING(kSequence);
  const cv::Point2f shift(12.f, -7.f);
  const ShiftedPair p = shiftedPair(shift);
  LightGlueMatcher lightglue(kLightGlue, Device::Cpu, {640, 480});
  const auto matches = lightglue.match({p.pa, p.a.descriptors}, {p.pb, p.b.descriptors});
  const auto ratio = RatioTestMatcher().match({p.pa, p.a.descriptors}, {p.pb, p.b.descriptors});

  // SuperPoint re-detects a shifted corner up to ~2 px away (integer NMS
  // positions), so a match is correct within 4 px of the true shift.
  auto precision = [&](const std::vector<cv::DMatch>& ms) {
    std::size_t correct = 0;
    for (const auto& m : ms)
      if (cv::norm(p.pb[m.trainIdx] - (p.pa[m.queryIdx] + shift)) < 4.0) ++correct;
    return static_cast<double>(correct) / static_cast<double>(ms.size());
  };
  for (const auto& m : matches) {
    EXPECT_GE(m.distance, 0.f);
    EXPECT_LE(m.distance, 0.9f);  // score >= 0.1
  }
  const auto t = lightglue.lastTiming();
  std::cout << "LightGlue " << matches.size() << " matches, precision " << precision(matches) << "; ratio test "
            << ratio.size() << ", precision " << precision(ratio) << "; inference " << t.inference_ms << " ms\n";
  EXPECT_GT(matches.size(), 400u);
  EXPECT_GT(precision(matches), 0.98);
  EXPECT_GE(precision(matches), precision(ratio));
}

TEST(LightGlue, DirectMLMatchesCpu) {
  SKIP_IF_MISSING(kSuperPoint);
  SKIP_IF_MISSING(kLightGlue);
  SKIP_IF_MISSING(kSequence);
  const ShiftedPair p = shiftedPair({5.f, 3.f});
  std::optional<LightGlueMatcher> gpu;
  try {
    gpu.emplace(kLightGlue, Device::DirectML, cv::Size(640, 480));
  } catch (const Ort::Exception& e) {
    GTEST_SKIP() << "DirectML unavailable: " << e.what();
  }
  LightGlueMatcher cpu(kLightGlue, Device::Cpu, {640, 480});
  const auto a = cpu.match({p.pa, p.a.descriptors}, {p.pb, p.b.descriptors});
  const auto b = gpu->match({p.pa, p.a.descriptors}, {p.pb, p.b.descriptors});
  std::set<std::pair<int, int>> in_cpu;
  for (const auto& m : a) in_cpu.emplace(m.queryIdx, m.trainIdx);
  std::size_t shared = 0;
  for (const auto& m : b) shared += in_cpu.count({m.queryIdx, m.trainIdx});
  EXPECT_GT(static_cast<double>(shared), 0.98 * static_cast<double>(std::max(a.size(), b.size())));
}

TEST(LightGlue, PaddingToTheStaticSizeKeepsTheMatches) {
  SKIP_IF_MISSING(kSuperPoint);
  SKIP_IF_MISSING(kLightGlue);
  SKIP_IF_MISSING(kSequence);
  const ShiftedPair p = shiftedPair({9.f, 4.f});
  // Fewer keypoints than the static size on both sides, and unequal counts.
  const std::span<const cv::Point2f> pa(p.pa.data(), 900), pb(p.pb.data(), 850);
  const cv::Mat da = p.a.descriptors.rowRange(0, 900), db = p.b.descriptors.rowRange(0, 850);

  LightGlueMatcher dynamic(kLightGlue, Device::Cpu, {640, 480});
  LightGlueMatcher padded(kLightGlue, Device::Cpu, {640, 480}, 0.0f, 1000);
  const auto a = dynamic.match({pa, da}, {pb, db});
  const auto b = padded.match({pa, da}, {pb, db});
  std::set<std::pair<int, int>> in_dynamic;
  for (const auto& m : a) in_dynamic.emplace(m.queryIdx, m.trainIdx);
  std::size_t shared = 0;
  for (const auto& m : b) {
    EXPECT_LT(m.queryIdx, 900);
    EXPECT_LT(m.trainIdx, 850);
    shared += in_dynamic.count({m.queryIdx, m.trainIdx});
  }
  std::cout << "dynamic " << a.size() << " matches, padded " << b.size() << ", shared " << shared << '\n';
  EXPECT_GT(static_cast<double>(shared), 0.98 * static_cast<double>(std::max(a.size(), b.size())));
}

TEST(LightGlue, RejectsOtherModelsAndBinaryDescriptors) {
  SKIP_IF_MISSING(kSuperPoint);
  SKIP_IF_MISSING(kLightGlue);
  EXPECT_THROW(LightGlueMatcher(kSuperPoint, Device::Cpu, {640, 480}), std::runtime_error);
  LightGlueMatcher lightglue(kLightGlue, Device::Cpu, {640, 480});
  const std::vector<cv::Point2f> points(10);
  const cv::Mat orb = cv::Mat::zeros(10, 32, CV_8U);
  EXPECT_THROW(lightglue.match({points, orb}, {points, orb}), std::invalid_argument);
  EXPECT_TRUE(lightglue.match({{}, cv::Mat()}, {points, cv::Mat::zeros(10, 256, CV_32F)}).empty());
}
