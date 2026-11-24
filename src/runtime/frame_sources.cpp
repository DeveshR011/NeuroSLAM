#include "runtime/frame_sources.hpp"

#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace neuroslam {
namespace {

using Clock = std::chrono::steady_clock;

double secondsSince(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

}  // namespace

TumReplaySource::TumReplaySource(TumSequence sequence, const ReplayOptions& options)
    : sequence_(std::move(sequence)), options_(options) {
  if (options_.fps <= 0.0) throw std::invalid_argument("TumReplaySource: fps must be > 0");
  if (options_.pingpong && (options_.duration_s <= 0.0 || sequence_.frames.size() < 2)) {
    throw std::invalid_argument("TumReplaySource: pingpong needs a duration and at least 2 frames");
  }
}

std::optional<RgbdFrame> TumReplaySource::next() {
  if (emitted_ == 0) start_ = Clock::now();
  const double stream_time = static_cast<double>(emitted_) / options_.fps;
  if (options_.duration_s > 0.0 && stream_time >= options_.duration_s) return std::nullopt;

  const std::uint64_t n = sequence_.frames.size();
  std::uint64_t index = emitted_;
  if (options_.pingpong) {
    const std::uint64_t period = 2 * (n - 1);
    const std::uint64_t k = emitted_ % period;
    index = k < n ? k : period - k;
  } else if (emitted_ >= n) {
    return std::nullopt;
  }

  if (options_.realtime) {
    std::this_thread::sleep_until(start_ + std::chrono::duration_cast<Clock::duration>(
                                               std::chrono::duration<double>(stream_time)));
  }
  RgbdFrame frame = loadFrame(sequence_, static_cast<std::size_t>(index));
  frame.id = emitted_;
  if (options_.pingpong) frame.timestamp = stream_time;
  ++emitted_;
  return frame;
}

void TumReplaySource::restartPacing() {
  start_ = Clock::now() - std::chrono::duration_cast<Clock::duration>(
                              std::chrono::duration<double>(static_cast<double>(emitted_) / options_.fps));
}

CameraSource::CameraSource(const CameraOptions& options) : options_(options) {
  if (!capture_.open(options.index, cv::CAP_MSMF)) {
    throw std::runtime_error("cannot open camera " + std::to_string(options.index));
  }
  capture_.set(cv::CAP_PROP_FRAME_WIDTH, options.size.width);
  capture_.set(cv::CAP_PROP_FRAME_HEIGHT, options.size.height);
  capture_.set(cv::CAP_PROP_FPS, options.fps);
  const cv::Size actual(static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_WIDTH)),
                        static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_HEIGHT)));
  if (actual != options.size) {
    throw std::runtime_error("camera delivers " + std::to_string(actual.width) + "x" + std::to_string(actual.height) +
                             ", calibration is for " + std::to_string(options.size.width) + "x" +
                             std::to_string(options.size.height));
  }
}

double CameraSource::reportedFps() const { return capture_.get(cv::CAP_PROP_FPS); }

std::optional<RgbdFrame> CameraSource::next() {
  if (emitted_ > 0 && secondsSince(start_) >= options_.duration_s) return std::nullopt;
  RgbdFrame frame;
  if (!capture_.read(frame.color) || frame.color.empty()) return std::nullopt;
  if (emitted_ == 0) start_ = Clock::now();
  cv::cvtColor(frame.color, frame.gray, cv::COLOR_BGR2GRAY);
  frame.id = emitted_++;
  frame.timestamp = secondsSince(start_);
  return frame;
}

VideoSource::VideoSource(const std::filesystem::path& file, VideoOptions options) : options_(std::move(options)) {
  if (!std::filesystem::is_regular_file(file) || !capture_.open(file.string(), cv::CAP_ANY)) {
    throw std::runtime_error("cannot open video " + file.string());
  }
  if (options_.fps <= 0.0) options_.fps = capture_.get(cv::CAP_PROP_FPS);
  if (!(options_.fps > 0.0)) throw std::runtime_error("video " + file.string() + " reports no frame rate: give one");
  size_ = {static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_WIDTH)),
           static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_HEIGHT))};
}

double VideoSource::reportedFrameCount() const { return capture_.get(cv::CAP_PROP_FRAME_COUNT); }

std::optional<RgbdFrame> VideoSource::next() {
  if (emitted_ == 0) start_ = Clock::now();
  const double stream_time = static_cast<double>(emitted_) / options_.fps;
  if (options_.duration_s > 0.0 && stream_time >= options_.duration_s) return std::nullopt;

  RgbdFrame frame;
  if (!capture_.read(frame.color) || frame.color.empty()) return std::nullopt;
  if (!options_.timestamps.empty() && emitted_ >= options_.timestamps.size()) {
    throw std::runtime_error("the video has more frames than the " + std::to_string(options_.timestamps.size()) +
                             " timestamps given");
  }
  if (options_.realtime) {
    std::this_thread::sleep_until(start_ + std::chrono::duration_cast<Clock::duration>(
                                               std::chrono::duration<double>(stream_time)));
  }
  cv::cvtColor(frame.color, frame.gray, cv::COLOR_BGR2GRAY);
  frame.timestamp = options_.timestamps.empty() ? stream_time : options_.timestamps[emitted_];
  frame.id = emitted_++;
  return frame;
}

cv::VideoWriter openVideoWriter(const std::filesystem::path& file, double fps, cv::Size size) {
  const std::string ext = file.extension().string();
  cv::VideoWriter writer;
  if (ext == ".mp4") {
    writer.open(file.string(), cv::CAP_MSMF, cv::VideoWriter::fourcc('H', '2', '6', '4'), fps, size);
  } else if (ext == ".avi") {
    writer.open(file.string(), cv::CAP_OPENCV_MJPEG, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), fps, size);
  } else {
    throw std::runtime_error("video files must be .mp4 or .avi: " + file.string());
  }
  if (!writer.isOpened()) throw std::runtime_error("cannot write video " + file.string());
  return writer;
}

}  // namespace neuroslam
