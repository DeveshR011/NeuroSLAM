#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include "io/calibration.hpp"
#include "runtime/bounded_queue.hpp"
#include "runtime/frame_sources.hpp"
#include "runtime/pipeline.hpp"

using namespace neuroslam;
using namespace std::chrono_literals;

TEST(BoundedQueue, DropOldestKeepsTheNewestItems) {
  BoundedQueue<int> q(2, OverflowPolicy::DropOldest);
  for (int i = 0; i < 5; ++i) EXPECT_TRUE(q.push(i));
  EXPECT_EQ(q.dropped(), 3u);
  EXPECT_EQ(q.maxDepth(), 2u);
  q.close();
  EXPECT_EQ(q.pop(), 3);
  EXPECT_EQ(q.pop(), 4);
  EXPECT_EQ(q.pop(), std::nullopt);
  EXPECT_FALSE(q.push(5));
}

TEST(BoundedQueue, BlockingQueueHandsOverEverythingInOrder) {
  BoundedQueue<int> q(2, OverflowPolicy::Block);
  std::jthread producer([&] {
    for (int i = 0; i < 200; ++i) q.push(i);
    q.close();
  });
  int expected = 0;
  while (auto item = q.pop()) {
    EXPECT_EQ(*item, expected++);
    if (expected % 50 == 0) std::this_thread::sleep_for(1ms);  // let the producer hit the limit
  }
  EXPECT_EQ(expected, 200);
  EXPECT_EQ(q.dropped(), 0u);
  EXPECT_LE(q.maxDepth(), 2u);
}

namespace {

/// Stages around a counter source: every 5th frame is a keyframe.
PipelineStages fakeStages(int frames, std::chrono::microseconds capture_period, std::chrono::microseconds track_time,
                          std::vector<std::uint64_t>* keyframes) {
  PipelineStages stages;
  auto next = std::make_shared<int>(0);
  stages.capture = [=]() -> std::optional<RgbdFrame> {
    if (*next == frames) return std::nullopt;
    std::this_thread::sleep_for(capture_period);
    RgbdFrame f;
    f.id = static_cast<std::uint64_t>((*next)++);
    return f;
  };
  stages.perceive = [](RgbdFrame&) { return Features{}; };
  stages.track = [=](const RgbdFrame& f, const Features&) {
    std::this_thread::sleep_for(track_time);
    TrackResult r;
    r.status = TrackStatus::Tracked;
    r.is_keyframe = f.id % 5 == 0;
    return r;
  };
  stages.keyframe = [=](const RgbdFrame& f, const Features&, const TrackResult&) { keyframes->push_back(f.id); };
  return stages;
}

}  // namespace

TEST(Pipeline, FastStagesTrackEveryFrameInOrder) {
  std::vector<std::uint64_t> keyframes;
  // A paced source (sleeps are >= 1 ms, up to 15.6 ms on Windows) and instant stages.
  const PipelineReport report = runPipeline(fakeStages(40, 1000us, 0us, &keyframes));
  ASSERT_EQ(report.frames.size(), 40u);
  for (std::size_t i = 0; i < report.frames.size(); ++i) EXPECT_EQ(report.frames[i].id, i);
  EXPECT_EQ(report.capture_queue.dropped, 0u);
  ASSERT_EQ(keyframes.size(), 8u);
  for (std::size_t i = 0; i < keyframes.size(); ++i) EXPECT_EQ(keyframes[i], 5 * i);
  EXPECT_EQ(report.end_to_end_ms.count(), 40u);
}

TEST(Pipeline, SlowTrackingDropsOldestCapturedFramesAndStaysBounded) {
  std::vector<std::uint64_t> keyframes;
  PipelineConfig config;
  config.capture_capacity = 2;
  // Unpaced source, tracking >= 1 ms per frame: capture must outrun tracking.
  const PipelineReport report = runPipeline(fakeStages(200, 0us, 1000us, &keyframes), config);

  EXPECT_EQ(report.captured, 200u);
  EXPECT_GT(report.capture_queue.dropped, 50u);
  EXPECT_EQ(report.frames.size() + report.capture_queue.dropped, report.captured);
  EXPECT_LE(report.capture_queue.max_depth, 2u);
  EXPECT_LE(report.perception_queue.max_depth, 2u);
  for (std::size_t i = 1; i < report.frames.size(); ++i) EXPECT_LT(report.frames[i - 1].id, report.frames[i].id);
}

TEST(Pipeline, BlockingCaptureProcessesEveryFrameAndCountsLive) {
  std::vector<std::uint64_t> keyframes;
  PipelineCounters counters;
  PipelineConfig config;
  config.drop_frames = false;  // the evaluation mode of the studio
  config.counters = &counters;
  // The same overload as above, but the source now waits instead of dropping.
  const PipelineReport report = runPipeline(fakeStages(200, 0us, 1000us, &keyframes), config);

  ASSERT_EQ(report.frames.size(), 200u);
  EXPECT_EQ(report.capture_queue.dropped, 0u);
  for (std::size_t i = 0; i < report.frames.size(); ++i) EXPECT_EQ(report.frames[i].id, i);
  EXPECT_EQ(counters.captured.load(), 200u);
  EXPECT_EQ(counters.tracked.load(), 200u);
  EXPECT_EQ(counters.dropped.load(), 0u);
}

TEST(Pipeline, StageExceptionStopsThePipelineAndPropagates) {
  std::vector<std::uint64_t> keyframes;
  PipelineStages stages = fakeStages(1000, 100us, 0us, &keyframes);
  stages.track = [](const RgbdFrame& f, const Features&) -> TrackResult {
    if (f.id == 10) throw std::runtime_error("tracking failed");
    return {};
  };
  EXPECT_THROW(runPipeline(stages), std::runtime_error);
}

TEST(Calibration, ReadsOpenCvCalibrationFiles) {
  const auto path = std::filesystem::temp_directory_path() / "neuroslam_test_calib.yaml";
  {
    cv::FileStorage fs(path.string(), cv::FileStorage::WRITE);
    fs << "image_width" << 640 << "image_height" << 480;
    fs << "camera_matrix" << cv::Mat(cv::Matx33d(500, 0, 320, 0, 510, 240, 0, 0, 1));
    fs << "distortion_coefficients" << cv::Mat(cv::Matx<double, 1, 5>(0.1, -0.2, 0.001, 0.002, 0.05));
  }
  const CameraCalibration calib = loadCameraCalibration(path);
  std::filesystem::remove(path);
  EXPECT_EQ(calib.image_size, cv::Size(640, 480));
  EXPECT_DOUBLE_EQ(calib.intrinsics.fx, 500);
  EXPECT_DOUBLE_EQ(calib.intrinsics.fy, 510);
  EXPECT_DOUBLE_EQ(calib.intrinsics.cx, 320);
  EXPECT_DOUBLE_EQ(calib.intrinsics.cy, 240);
  EXPECT_DOUBLE_EQ(calib.intrinsics.dist[4], 0.05);
  EXPECT_THROW(loadCameraCalibration(path), std::runtime_error);
}

namespace {

// Frame i: a colour gradient and a white square at x = 20 + 8 i.
cv::Mat syntheticVideoFrame(int i) {
  cv::Mat frame(240, 320, CV_8UC3);
  for (int y = 0; y < frame.rows; ++y) {
    for (int x = 0; x < frame.cols; ++x) {
      frame.at<cv::Vec3b>(y, x) = {static_cast<uchar>(20 * i), static_cast<uchar>(x / 2), static_cast<uchar>(y)};
    }
  }
  cv::rectangle(frame, cv::Rect(20 + 8 * i, 60, 60, 60), cv::Scalar(255, 255, 255), cv::FILLED);
  return frame;
}

std::filesystem::path writeSyntheticVideo(const std::string& name, int frames, double fps) {
  const auto path = std::filesystem::temp_directory_path() / name;
  cv::VideoWriter writer = openVideoWriter(path, fps, {320, 240});
  for (int i = 0; i < frames; ++i) writer.write(syntheticVideoFrame(i));
  writer.release();
  return path;
}

}  // namespace

TEST(VideoSource, ReadsBackEveryFrameOfMp4AndAviFiles) {
  for (const char* name : {"neuroslam_test_video.mp4", "neuroslam_test_video.avi"}) {
    SCOPED_TRACE(name);
    const auto path = writeSyntheticVideo(name, 12, 10.0);
    VideoOptions options;
    options.realtime = false;
    {
      VideoSource source(path, options);
      EXPECT_EQ(source.frameSize(), cv::Size(320, 240));
      EXPECT_NEAR(source.fps(), 10.0, 1e-3);
      std::uint64_t n = 0;
      while (const auto frame = source.next()) {
        ASSERT_LT(n, 12u);
        EXPECT_EQ(frame->id, n);
        EXPECT_NEAR(frame->timestamp, n / source.fps(), 1e-9);
        EXPECT_EQ(frame->gray.type(), CV_8UC1);
        EXPECT_TRUE(frame->depth.empty());
        // The right frame: the square is where frame n put it.
        const cv::Rect square = cv::boundingRect(frame->gray > 215);
        EXPECT_NEAR(square.x, 20.0 + 8.0 * n, 2.0) << "frame " << n;
        EXPECT_NEAR(square.width, 60.0, 4.0) << "frame " << n;
        // Colours survive the lossy codecs: H.264 within 5 levels on average;
        // Media Foundation decodes OpenCV's Motion JPEG 8-14 levels off.
        cv::Mat diff;
        cv::absdiff(frame->color, syntheticVideoFrame(static_cast<int>(n)), diff);
        const cv::Scalar mean_diff = cv::mean(diff);
        EXPECT_LT(std::max({mean_diff[0], mean_diff[1], mean_diff[2]}), 16.0) << "frame " << n;
        ++n;
      }
      EXPECT_EQ(n, 12u);
    }
    std::filesystem::remove(path);
  }
}

TEST(VideoSource, StopsAfterTheDurationAndUsesGivenTimestamps) {
  const auto path = writeSyntheticVideo("neuroslam_test_video_ts.avi", 12, 10.0);
  VideoOptions options;
  options.realtime = false;
  options.duration_s = 0.5;
  for (int i = 0; i < 12; ++i) options.timestamps.push_back(1000.0 + 0.033 * i);
  {
    VideoSource source(path, options);
    std::vector<double> timestamps;
    while (const auto frame = source.next()) timestamps.push_back(frame->timestamp);
    EXPECT_EQ(timestamps, std::vector<double>(options.timestamps.begin(), options.timestamps.begin() + 5));
  }
  options.duration_s = 0.0;
  options.timestamps.resize(3);
  {
    VideoSource source(path, options);
    for (int i = 0; i < 3; ++i) EXPECT_TRUE(source.next().has_value());
    EXPECT_THROW(source.next(), std::runtime_error);  // a fourth frame without a timestamp
  }
  std::filesystem::remove(path);
  EXPECT_THROW(VideoSource(path, options), std::runtime_error);
  EXPECT_THROW(openVideoWriter(std::filesystem::temp_directory_path() / "neuroslam_test_video.mkv", 10.0, {320, 240}),
               std::runtime_error);
}
