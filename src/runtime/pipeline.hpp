#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "core/frame.hpp"
#include "core/latency.hpp"
#include "features/features.hpp"
#include "odometry/rgbd_odometry.hpp"

namespace neuroslam {

/// The work of each stage. The runtime owns threads and queues only; the
/// algorithms are whatever the caller plugs in.
struct PipelineStages {
  std::function<std::optional<RgbdFrame>()> capture;  // nullopt ends the stream
  std::function<Features(RgbdFrame&)> perceive;       // features; may also fill frame.depth
  std::function<TrackResult(const RgbdFrame&, const Features&)> track;
  // Optional. Runs on its own thread for every keyframe, in order, never dropped.
  std::function<void(const RgbdFrame&, const Features&, const TrackResult&)> keyframe;
};

/// Live counters, updated while the pipeline runs (for a GUI or a monitor).
struct PipelineCounters {
  std::atomic<std::size_t> captured{0};
  std::atomic<std::size_t> dropped{0};
  std::atomic<std::size_t> tracked{0};
};

struct PipelineConfig {
  std::size_t capture_capacity = 2;     // drop-oldest: overload drops frames here
  std::size_t perception_capacity = 2;  // blocking: back-pressure to the capture queue
  std::size_t keyframe_capacity = 64;   // blocking: keyframes are never dropped
  // false: the capture queue blocks too, so every frame is processed and the
  // result equals the sequential app (evaluation mode; the source slows down).
  bool drop_frames = true;
  PipelineCounters* counters = nullptr;  // optional, owned by the caller
};

struct QueueStats {
  std::size_t pushed = 0;
  std::size_t dropped = 0;
  std::size_t max_depth = 0;
  std::size_t capacity = 0;
};

struct TrackedFrame {
  std::uint64_t id = 0;
  double timestamp = 0.0;
  TrackResult result;
};

struct PipelineReport {
  std::vector<TrackedFrame> frames;  // every tracked frame, in capture order
  std::size_t captured = 0;
  double wall_s = 0.0;
  double stream_s = 0.0;  // first to last captured frame; excludes source start-up
                          // (a webcam can take seconds to deliver its first frame)
  QueueStats capture_queue, perception_queue, keyframe_queue;
  LatencyStats capture_ms;      // time inside capture() (load / wait for the camera)
  LatencyStats perceive_ms, track_ms;
  LatencyStats keyframe_ms;     // per keyframe
  LatencyStats end_to_end_ms;   // capture() returned -> pose available
};

/// Runs capture -> perception -> tracking -> keyframe stages on four threads
/// connected by bounded queues, until capture() returns nullopt and every
/// queue is drained. If tracking falls behind, the capture queue fills and the
/// oldest captured frame is dropped (and counted); perception and tracking
/// never skip a frame they have accepted. The first exception thrown by a
/// stage stops the pipeline and is rethrown here.
PipelineReport runPipeline(const PipelineStages& stages, const PipelineConfig& config = {});

}  // namespace neuroslam
