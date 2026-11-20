#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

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

}  // namespace neuroslam
