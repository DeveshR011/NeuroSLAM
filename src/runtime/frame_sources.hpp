#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include "core/frame.hpp"
#include "io/tum_dataset.hpp"

namespace neuroslam {

struct ReplayOptions {
  double fps = 30.0;
  bool realtime = true;     // release frames at `fps`; false = as fast as they load
  bool pingpong = false;    // forward, backward, forward, ...: motion stays continuous
  double duration_s = 0.0;  // stop after this long (of stream time); 0 = one pass
};

/// Plays a TUM sequence like a live camera. Frames are loaded from disk on the
/// calling thread and released on a fixed schedule, so a slow consumer cannot
/// slow the source down. Frame ids count emitted frames. In pingpong mode the
/// timestamps are stream time (frame / fps), since the dataset's repeat.
class TumReplaySource {
 public:
  TumReplaySource(TumSequence sequence, const ReplayOptions& options);

  std::optional<RgbdFrame> next();
  const CameraIntrinsics& camera() const { return sequence_.camera; }

  /// Restarts the schedule so the next frame is due now, e.g. after a pause;
  /// otherwise the frames missed while paused would be released in a burst.
  void restartPacing();

 private:
  TumSequence sequence_;
  ReplayOptions options_;
  std::uint64_t emitted_ = 0;
  std::chrono::steady_clock::time_point start_;
};

struct CameraOptions {
  int index = 0;
  cv::Size size{640, 480};  // must match the calibration
  double fps = 30.0;        // requested; the camera may deliver less
  double duration_s = 30.0;
};

/// Colour camera through Media Foundation (Windows). Frames have no depth;
/// timestamps are seconds since the first frame.
class CameraSource {
 public:
  /// Throws std::runtime_error if the camera cannot be opened at `options.size`.
  explicit CameraSource(const CameraOptions& options);

  std::optional<RgbdFrame> next();
  double reportedFps() const;

 private:
  CameraOptions options_;
  cv::VideoCapture capture_;
  std::uint64_t emitted_ = 0;
  std::chrono::steady_clock::time_point start_;
};

struct VideoOptions {
  double fps = 0.0;          // release rate; 0 = the file's frame rate
  bool realtime = true;      // release frames at `fps`, like a camera; false = as fast as they decode
  double duration_s = 0.0;   // stop after this much stream time; 0 = the whole file
  // Frame i's timestamp, e.g. from the TUM sequence a video was recorded from;
  // empty = i / fps. A video with more frames than timestamps is an error.
  std::vector<double> timestamps;
};

/// Colour frames from a video file, read by whichever OpenCV backend opens it
/// (on Windows, Media Foundation: MP4 with H.264, AVI with Motion JPEG and
/// others). Frames have no depth.
class VideoSource {
 public:
  /// Throws std::runtime_error if the file cannot be opened, or if it reports
  /// no frame rate and `options.fps` is 0.
  VideoSource(const std::filesystem::path& file, VideoOptions options);

  std::optional<RgbdFrame> next();
  cv::Size frameSize() const { return size_; }
  double fps() const { return options_.fps; }
  /// As the container reports it; may be approximate.
  double reportedFrameCount() const;

 private:
  VideoOptions options_;
  cv::VideoCapture capture_;
  cv::Size size_;
  std::uint64_t emitted_ = 0;
  std::chrono::steady_clock::time_point start_;
};

/// Opens a video file for writing colour frames of `size` at `fps`: ".mp4" is
/// H.264 through Media Foundation, ".avi" is Motion JPEG (OpenCV's own
/// encoder). Throws std::runtime_error for other extensions or on failure.
cv::VideoWriter openVideoWriter(const std::filesystem::path& file, double fps, cv::Size size);

}  // namespace neuroslam
