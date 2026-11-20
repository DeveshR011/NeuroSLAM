// The Perception Studio's run engine (no Qt): start, pause, resume and stop on
// a real sequence. Skips when the TUM fr1/xyz sequence is not in data/.

#include <chrono>
#include <filesystem>
#include <functional>
#include <thread>

#include <gtest/gtest.h>

#include "session.hpp"

using namespace neuroslam;
using namespace neuroslam::studio;
using namespace std::chrono_literals;

namespace {

const std::filesystem::path kSequence = std::filesystem::path(NEUROSLAM_DATA_DIR) / "rgbd_dataset_freiburg1_xyz";

bool waitFor(const std::function<bool()>& done, std::chrono::milliseconds timeout) {
  const auto end = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < end) {
    if (done()) return true;
    std::this_thread::sleep_for(10ms);
  }
  return done();
}

bool ended(const Session& s) { return s.state() == SessionState::Finished || s.state() == SessionState::Failed; }

SessionConfig orbConfig() {
  SessionConfig c;
  c.dataset = kSequence;
  c.features = "orb";  // no model files needed
  c.slam = false;
  c.every_frame = true;
  return c;
}

}  // namespace

TEST(StudioSession, PauseHoldsTheSourceAndResumeFinishesEveryFrame) {
  if (!std::filesystem::exists(kSequence)) GTEST_SKIP() << "missing " << kSequence;
  Session session;
  SessionConfig config = orbConfig();
  config.pacing = true;
  config.duration_s = 2.0;  // 60 frames at 30 FPS
  session.start(config);

  ASSERT_TRUE(waitFor([&] { return session.telemetry().tracked >= 10; }, 10s)) << session.message();
  session.setPaused(true);
  EXPECT_EQ(session.state(), SessionState::Paused);
  std::this_thread::sleep_for(400ms);  // frames already captured drain
  const std::size_t held = session.telemetry().tracked;
  std::this_thread::sleep_for(400ms);
  EXPECT_EQ(session.telemetry().tracked, held);
  EXPECT_LT(held, 60u);

  session.setPaused(false);
  EXPECT_EQ(session.state(), SessionState::Running);
  ASSERT_TRUE(waitFor([&] { return ended(session); }, 20s));
  ASSERT_EQ(session.state(), SessionState::Finished) << session.message();
  const auto result = session.result();
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->frames, 60u);
  EXPECT_EQ(result->dropped, 0u);
  ASSERT_TRUE(result->final.has_value());  // fr1/xyz has ground truth
  EXPECT_LT(result->final->ate_rmse_m, 0.10);

  const MapState map = session.map(0);
  EXPECT_EQ(map.new_clouds.size(), result->keyframes);
  EXPECT_EQ(map.trajectory.size(), 60u);
  EXPECT_FALSE(map.groundtruth.empty());
  EXPECT_GT(session.frame().seq, 0u);
}

TEST(StudioSession, StopEndsTheRunEarlyAndKeepsTheResult) {
  if (!std::filesystem::exists(kSequence)) GTEST_SKIP() << "missing " << kSequence;
  Session session;
  SessionConfig config = orbConfig();
  config.pacing = false;
  session.start(config);
  EXPECT_THROW(session.start(config), std::logic_error);  // one run at a time

  ASSERT_TRUE(waitFor([&] { return session.telemetry().tracked >= 20; }, 10s)) << session.message();
  session.stop();
  ASSERT_TRUE(waitFor([&] { return ended(session); }, 10s));
  ASSERT_EQ(session.state(), SessionState::Finished) << session.message();
  const auto result = session.result();
  ASSERT_TRUE(result.has_value());
  EXPECT_GE(result->frames, 20u);
  EXPECT_LT(result->frames, 792u);
  EXPECT_EQ(result->frames, result->captured);  // nothing dropped in evaluation mode
}
