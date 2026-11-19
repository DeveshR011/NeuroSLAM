// Tests that need the ONNX models (scripts/fetch_deps.ps1) or the TUM fr1/xyz
// sequence. They are skipped, not failed, when those files are absent.
#include <filesystem>
#include <iostream>
#include <optional>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include "depth/neural_depth.hpp"
#include "eval/depth_metrics.hpp"
#include "features/superpoint.hpp"
#include "inference/onnx_model.hpp"
#include "io/tum_dataset.hpp"

using namespace neuroslam;

namespace {

const std::filesystem::path kModels = NEUROSLAM_MODELS_DIR;
const std::filesystem::path kSequence = std::filesystem::path(NEUROSLAM_DATA_DIR) / "rgbd_dataset_freiburg1_xyz";
const std::filesystem::path kDepthModel = kModels / "depth_anything_v2_vits_indoor_dynamic.onnx";
const std::filesystem::path kSuperPoint = kModels / "superpoint.onnx";

#define SKIP_IF_MISSING(path) \
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "missing " << (path)

RgbdFrame firstTumFrame() { return loadFrame(openTumSequence(kSequence), 0); }

}  // namespace

TEST(OnnxModel, DescribesModelInputsAndOutputs) {
  for (const auto& path : {kSuperPoint, kDepthModel}) {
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
