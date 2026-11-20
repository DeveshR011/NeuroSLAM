#include "runtime/pipeline.hpp"

#include <atomic>
#include <chrono>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

#include "runtime/bounded_queue.hpp"

namespace neuroslam {
namespace {

using Clock = std::chrono::steady_clock;

struct Captured {
  RgbdFrame frame;
  Clock::time_point captured_at;
};

struct Perceived {
  RgbdFrame frame;
  Features features;
  Clock::time_point captured_at;
};

struct KeyframeJob {
  RgbdFrame frame;
  Features features;
  TrackResult result;
};

template <typename T>
QueueStats statsOf(const BoundedQueue<T>& q) {
  return {q.pushed(), q.dropped(), q.maxDepth(), q.capacity()};
}

}  // namespace

PipelineReport runPipeline(const PipelineStages& stages, const PipelineConfig& config) {
  if (!stages.capture || !stages.perceive || !stages.track) {
    throw std::invalid_argument("runPipeline: capture, perceive and track are required");
  }
  BoundedQueue<Captured> captured(config.capture_capacity,
                                  config.drop_frames ? OverflowPolicy::DropOldest : OverflowPolicy::Block);
  PipelineCounters* counters = config.counters;
  BoundedQueue<Perceived> perceived(config.perception_capacity, OverflowPolicy::Block);
  BoundedQueue<KeyframeJob> keyframes(config.keyframe_capacity, OverflowPolicy::Block);

  std::mutex error_mutex;
  std::exception_ptr error;
  std::atomic<bool> failed{false};
  auto fail = [&] {
    {
      std::lock_guard lock(error_mutex);
      if (!error) error = std::current_exception();
    }
    failed = true;
    captured.close();
    perceived.close();
    keyframes.close();
  };

  // Each stat is written by exactly one thread and read after the joins.
  PipelineReport report;
  const Stopwatch wall;
  {
    std::jthread capture_thread([&] {
      try {
        Clock::time_point first;
        while (!failed) {
          const Stopwatch t;
          std::optional<RgbdFrame> frame = stages.capture();
          if (!frame) break;
          const Clock::time_point now = Clock::now();
          report.capture_ms.add(t.elapsedMs());
          if (report.captured++ == 0) first = now;
          report.stream_s = std::chrono::duration<double>(now - first).count();
          if (!captured.push({std::move(*frame), now})) break;
          if (counters) {
            counters->captured = report.captured;
            counters->dropped = captured.dropped();
          }
        }
      } catch (...) {
        fail();
      }
      captured.close();
    });

    std::jthread perception_thread([&] {
      try {
        while (auto item = captured.pop()) {
          const Stopwatch t;
          Features features = stages.perceive(item->frame);
          report.perceive_ms.add(t.elapsedMs());
          if (!perceived.push({std::move(item->frame), std::move(features), item->captured_at})) break;
        }
      } catch (...) {
        fail();
      }
      perceived.close();
    });

    std::jthread tracking_thread([&] {
      try {
        while (auto item = perceived.pop()) {
          const Stopwatch t;
          const TrackResult result = stages.track(item->frame, item->features);
          report.track_ms.add(t.elapsedMs());
          report.end_to_end_ms.add(
              std::chrono::duration<double, std::milli>(Clock::now() - item->captured_at).count());
          report.frames.push_back({item->frame.id, item->frame.timestamp, result});
          if (counters) ++counters->tracked;
          if (result.is_keyframe && stages.keyframe) {
            if (!keyframes.push({std::move(item->frame), std::move(item->features), result})) break;
          }
        }
      } catch (...) {
        fail();
      }
      keyframes.close();
    });

    std::jthread keyframe_thread([&] {
      try {
        while (auto job = keyframes.pop()) {
          const Stopwatch t;
          stages.keyframe(job->frame, job->features, job->result);
          report.keyframe_ms.add(t.elapsedMs());
        }
      } catch (...) {
        fail();
      }
    });
  }  // jthreads join here
  report.wall_s = wall.elapsedMs() / 1000.0;
  report.capture_queue = statsOf(captured);
  report.perception_queue = statsOf(perceived);
  report.keyframe_queue = statsOf(keyframes);
  if (error) std::rethrow_exception(error);
  return report;
}

}  // namespace neuroslam
