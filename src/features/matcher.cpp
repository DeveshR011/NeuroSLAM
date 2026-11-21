#include "features/matcher.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "core/latency.hpp"

namespace neuroslam {
namespace {

// Normalized position of padding keypoints: well outside the image ([-1, 1]).
constexpr float kPadCoordinate = -4.0f;

int indexOf(const std::vector<std::string>& names, const std::string& name) {
  const auto it = std::find(names.begin(), names.end(), name);
  return it == names.end() ? -1 : static_cast<int>(it - names.begin());
}

std::int64_t indexAt(const Ort::Value& v, std::size_t i) {
  if (v.GetTensorTypeAndShapeInfo().GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32)
    return v.GetTensorData<std::int32_t>()[i];
  return v.GetTensorData<std::int64_t>()[i];
}

}  // namespace

std::vector<cv::DMatch> RatioTestMatcher::match(const MatchInput& a, const MatchInput& b) {
  return matchDescriptors(a.descriptors, b.descriptors, ratio_);
}

std::vector<cv::Point2f> keypointPositions(const std::vector<cv::KeyPoint>& keypoints) {
  std::vector<cv::Point2f> points;
  points.reserve(keypoints.size());
  for (const cv::KeyPoint& k : keypoints) points.push_back(k.pt);
  return points;
}

cv::Point2f normalizeKeypoint(const cv::Point2f& pixel, cv::Size image_size) {
  const float scale = static_cast<float>(std::max(image_size.width, image_size.height)) / 2.0f;
  return {(pixel.x - image_size.width / 2.0f) / scale, (pixel.y - image_size.height / 2.0f) / scale};
}

LightGlueMatcher::LightGlueMatcher(const std::filesystem::path& model, Device device, cv::Size image_size,
                                   float min_score, int static_keypoints)
    : image_size_(image_size), min_score_(min_score), model_(model, device), static_keypoints_(static_keypoints) {
  if (static_keypoints_ > 0) {
    static_model_.emplace(model, device,
                          OnnxModel::DimensionOverrides{{"num_keypoints0", static_keypoints_},
                                                        {"num_keypoints1", static_keypoints_}});
  }
  const auto& inputs = model_.inputNames();
  for (const char* name : {"kpts0", "kpts1", "desc0", "desc1"}) input_slot_.push_back(indexOf(inputs, name));
  matches_output_ = indexOf(model_.outputNames(), "matches0");
  scores_output_ = indexOf(model_.outputNames(), "mscores0");
  const bool complete = inputs.size() == 4 && std::count(input_slot_.begin(), input_slot_.end(), -1) == 0;
  if (!complete || matches_output_ < 0 || scores_output_ < 0) {
    throw std::runtime_error("not a LightGlue model (expected inputs kpts0, kpts1, desc0, desc1 and outputs "
                             "matches0, mscores0):\n" + model_.describe());
  }
}

InferenceTiming LightGlueMatcher::lastTiming() const {
  const std::lock_guard lock(mutex_);
  return timing_;
}

std::vector<cv::DMatch> LightGlueMatcher::match(const MatchInput& a, const MatchInput& b) {
  if (a.points.empty() || b.points.empty()) return {};
  for (const MatchInput* in : {&a, &b}) {
    if (in->descriptors.type() != CV_32F || in->descriptors.rows != static_cast<int>(in->points.size()) ||
        !in->descriptors.isContinuous()) {
      throw std::invalid_argument("LightGlue needs one continuous float (SuperPoint) descriptor row per keypoint");
    }
  }
  const std::int64_t dim = a.descriptors.cols;
  if (b.descriptors.cols != dim) throw std::invalid_argument("LightGlue: descriptor sizes differ");

  const std::lock_guard lock(mutex_);
  Stopwatch t;
  const auto n0 = static_cast<std::int64_t>(a.points.size());
  const auto n1 = static_cast<std::int64_t>(b.points.size());
  // Shorter keypoint lists are padded up to the static size, so the compiled
  // session serves them too. Pads sit far outside the image with zero
  // descriptors; any match involving one is dropped below.
  const bool pinned = static_model_ && n0 <= static_keypoints_ && n1 <= static_keypoints_ && pad_to_static_;
  const std::int64_t m0 = pinned ? static_keypoints_ : n0;
  const std::int64_t m1 = pinned ? static_keypoints_ : n1;
  auto fillPoints = [&](std::vector<float>& out, std::span<const cv::Point2f> points, std::int64_t size) {
    out.assign(static_cast<std::size_t>(size) * 2, kPadCoordinate);
    for (std::size_t i = 0; i < points.size(); ++i) {
      const cv::Point2f p = normalizeKeypoint(points[i], image_size_);
      out[2 * i] = p.x;
      out[2 * i + 1] = p.y;
    }
  };
  auto fillDescriptors = [&](std::vector<float>& out, const cv::Mat& d, std::int64_t size) {
    out.assign(static_cast<std::size_t>(size * dim), 0.0f);
    std::copy(d.ptr<float>(), d.ptr<float>() + d.total(), out.begin());
  };
  fillPoints(kpts0_, a.points, m0);
  fillPoints(kpts1_, b.points, m1);
  fillDescriptors(desc0_, a.descriptors, m0);
  fillDescriptors(desc1_, b.descriptors, m1);
  const TensorInput named[4] = {{kpts0_.data(), kpts0_.size(), {1, m0, 2}},
                                {kpts1_.data(), kpts1_.size(), {1, m1, 2}},
                                {desc0_.data(), desc0_.size(), {1, m0, dim}},
                                {desc1_.data(), desc1_.size(), {1, m1, dim}}};
  std::vector<TensorInput> inputs(4);
  for (int i = 0; i < 4; ++i) inputs[input_slot_[i]] = named[i];
  timing_.preprocess_ms = t.elapsedMs();

  t = Stopwatch();
  const auto outputs = pinned ? static_model_->run(inputs) : model_.run(inputs);
  timing_.inference_ms = t.elapsedMs();

  // Either (M, 2) index pairs with M scores, or one index into image 1 per
  // keypoint of image 0 (-1 = unmatched) with one score each.
  t = Stopwatch();
  const Ort::Value& matches = outputs[matches_output_];
  const Ort::Value& scores = outputs[scores_output_];
  const auto shape = matches.GetTensorTypeAndShapeInfo().GetShape();
  const std::size_t elements = matches.GetTensorTypeAndShapeInfo().GetElementCount();
  const std::size_t score_count = scores.GetTensorTypeAndShapeInfo().GetElementCount();
  const float* score = scores.GetTensorData<float>();
  std::vector<cv::DMatch> result;
  auto keep = [&](std::int64_t i0, std::int64_t i1, float s) {
    if (i0 < 0 || i1 < 0 || i0 >= n0 || i1 >= n1 || s < min_score_) return;
    result.emplace_back(static_cast<int>(i0), static_cast<int>(i1), 1.0f - s);
  };
  if (!shape.empty() && shape.back() == 2 && elements == 2 * score_count) {
    for (std::size_t m = 0; m < score_count; ++m) keep(indexAt(matches, 2 * m), indexAt(matches, 2 * m + 1), score[m]);
  } else if (elements == static_cast<std::size_t>(m0) && score_count == elements) {
    for (std::size_t i = 0; i < elements; ++i) keep(static_cast<std::int64_t>(i), indexAt(matches, i), score[i]);
  } else {
    throw std::runtime_error("LightGlue: unexpected output shapes");
  }
  timing_.postprocess_ms = t.elapsedMs();
  return result;
}

}  // namespace neuroslam
