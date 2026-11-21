#pragma once

#include <filesystem>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "features/features.hpp"
#include "inference/onnx_model.hpp"

namespace neuroslam {

/// The keypoints of one image as a matcher sees them: pixel positions and
/// descriptors (row i describes points[i]).
struct MatchInput {
  std::span<const cv::Point2f> points;
  cv::Mat descriptors;
};

/// Finds correspondences between two images. Every result has queryIdx into
/// `a` and trainIdx into `b`; distance is lower for better matches.
class FeatureMatcher {
 public:
  virtual ~FeatureMatcher() = default;
  virtual std::vector<cv::DMatch> match(const MatchInput& a, const MatchInput& b) = 0;
};

/// Brute force + Lowe's ratio test (matchDescriptors); ignores positions.
class RatioTestMatcher final : public FeatureMatcher {
 public:
  explicit RatioTestMatcher(float ratio = 0.8f) : ratio_(ratio) {}
  std::vector<cv::DMatch> match(const MatchInput& a, const MatchInput& b) override;

 private:
  float ratio_;
};

/// The LightGlue export fetched by scripts/fetch_deps.ps1, inside the models directory.
inline constexpr char kLightGlueModelFile[] = "superpoint_lightglue_fused_cpu.onnx";

/// LightGlue (ICCV 2023) for SuperPoint features through ONNX Runtime: a
/// transformer that attends over both images' keypoints, positions included,
/// and returns mutual matches with a confidence. It needs SuperPoint's 256-d
/// float descriptors. The model's own filter keeps matches scoring above 0.1;
/// `min_score` can raise that. Calls are serialized; DirectML allows one Run
/// at a time per session, so concurrent threads should each own a matcher.
class LightGlueMatcher final : public FeatureMatcher {
 public:
  /// `image_size` is the size the keypoints were detected at (for normalization).
  /// `static_keypoints` > 0 also builds a session with both keypoint counts
  /// pinned to that value (DirectML compiles static graphs). It serves every
  /// pair with at most that many keypoints, padding shorter lists; larger
  /// pairs use the dynamic session.
  LightGlueMatcher(const std::filesystem::path& model, Device device, cv::Size image_size, float min_score = 0.0f,
                   int static_keypoints = 0);

  std::vector<cv::DMatch> match(const MatchInput& a, const MatchInput& b) override;

  InferenceTiming lastTiming() const;
  std::string describe() const { return model_.describe(); }

  /// Pad shorter keypoint lists to the static size (default) instead of using
  /// the slower dynamic session. Off only to compare the two.
  void setPadToStatic(bool pad) { pad_to_static_ = pad; }

 private:
  cv::Size image_size_;
  float min_score_;
  OnnxModel model_;
  int static_keypoints_ = 0;
  bool pad_to_static_ = true;
  std::optional<OnnxModel> static_model_;
  std::vector<int> input_slot_;  // kpts0, kpts1, desc0, desc1 -> model input index
  int matches_output_ = -1, scores_output_ = -1;
  mutable std::mutex mutex_;
  std::vector<float> kpts0_, kpts1_, desc0_, desc1_;
  InferenceTiming timing_;
};

/// Positions of `keypoints`, in order, for MatchInput.
std::vector<cv::Point2f> keypointPositions(const std::vector<cv::KeyPoint>& keypoints);

/// LightGlue's keypoint convention: pixels shifted to the image centre and
/// divided by half the longer image side, so the longer axis spans [-1, 1].
cv::Point2f normalizeKeypoint(const cv::Point2f& pixel, cv::Size image_size);

}  // namespace neuroslam
