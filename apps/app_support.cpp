#include "app_support.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numbers>
#include <stdexcept>

#include "eval/metrics.hpp"
#include "io/tum_dataset.hpp"

namespace neuroslam::app {

void printStage(const char* name, const LatencyStats& s) {
  if (s.count() == 0) return;
  std::printf("  %-18s mean %7.2f ms   p50 %7.2f ms   p95 %7.2f ms   max %7.2f ms   (n=%zu)\n", name, s.mean(),
              s.percentile(50), s.percentile(95), s.percentile(100), s.count());
}

void writeMap(const std::filesystem::path& path, const PointCloud& cloud) {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("cannot write " + path.string());
  if (path.extension() == ".pcd") writePcd(out, cloud);
  else writePly(out, cloud);
}

Vocabulary loadVocabulary(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("vocabulary " + path.string() +
                             " not found; train one with neuroslam_vocab, or pass --no-loops");
  }
  return Vocabulary::load(in);
}

std::optional<Trajectory> loadGroundtruth(const std::filesystem::path& sequence_dir) {
  std::ifstream in(sequence_dir / "groundtruth.txt");
  if (!in) return std::nullopt;
  return parseTumTrajectory(in);
}

void printAccuracy(const char* label, const Trajectory& estimate, const Trajectory& groundtruth) {
  const AteResult ate = computeAte(estimate, groundtruth);
  const AteResult ate_sim3 = computeAte(estimate, groundtruth, 0.02, /*align_scale=*/true);
  const RpeResult rpe = computeRpe(estimate, groundtruth);
  std::printf("Accuracy vs groundtruth: %s\n", label);
  std::printf("  ATE RMSE   %.4f m   (max %.4f m, %zu poses)\n", ate.rmse_m, ate.max_m, ate.pairs);
  std::printf("  ATE Sim3   %.4f m   (scale %.3f)\n", ate_sim3.rmse_m, ate_sim3.scale);
  std::printf("  RPE (1 s)  %.4f m   %.3f deg   (%zu pairs)\n", rpe.trans_rmse_m, rpe.rot_rmse_deg, rpe.pairs);
}

std::optional<Pose> groundtruthPoseAt(const Trajectory& groundtruth, double t, double max_dt) {
  const auto it = std::lower_bound(groundtruth.begin(), groundtruth.end(), t,
                                   [](const StampedPose& p, double v) { return p.timestamp < v; });
  const StampedPose* best = nullptr;
  if (it != groundtruth.end()) best = &*it;
  if (it != groundtruth.begin() && (!best || t - std::prev(it)->timestamp < best->timestamp - t)) {
    best = &*std::prev(it);
  }
  if (!best || std::abs(best->timestamp - t) > max_dt) return std::nullopt;
  return best->T_world_cam;
}

std::optional<LoopCheck> checkLoops(const std::vector<LoopClosure>& loops,
                                    const std::unordered_map<std::uint64_t, double>& timestamp_of,
                                    const Trajectory& groundtruth) {
  std::vector<double> trans_err, rot_err;
  for (const LoopClosure& loop : loops) {
    const auto gt_match = groundtruthPoseAt(groundtruth, timestamp_of.at(loop.match_id));
    const auto gt_query = groundtruthPoseAt(groundtruth, timestamp_of.at(loop.query_id));
    if (!gt_match || !gt_query) continue;
    const Pose error = (gt_match->inverse() * *gt_query).inverse() * loop.T_match_query;
    trans_err.push_back(error.translation().norm());
    rot_err.push_back(rotationAngle(error) * 180.0 / std::numbers::pi);
  }
  if (trans_err.empty()) return std::nullopt;
  LoopCheck c;
  c.checked = trans_err.size();
  c.over_10cm = static_cast<std::size_t>(std::count_if(trans_err.begin(), trans_err.end(), [](double e) { return e > 0.10; }));
  std::sort(trans_err.begin(), trans_err.end());
  std::sort(rot_err.begin(), rot_err.end());
  c.trans_median_m = trans_err[trans_err.size() / 2];
  c.trans_max_m = trans_err.back();
  c.rot_median_deg = rot_err[rot_err.size() / 2];
  c.rot_max_deg = rot_err.back();
  return c;
}

void printLoopCheck(const std::vector<LoopClosure>& loops, const std::unordered_map<std::uint64_t, double>& timestamp_of,
                    const Trajectory& groundtruth) {
  if (loops.empty() || groundtruth.empty()) return;
  const auto c = checkLoops(loops, timestamp_of, groundtruth);
  if (!c) return;
  std::printf("Loop edges vs groundtruth (%zu checked): translation median %.3f m, max %.3f m; "
              "rotation median %.2f deg, max %.2f deg; %zu over 10 cm\n",
              c->checked, c->trans_median_m, c->trans_max_m, c->rot_median_deg, c->rot_max_deg, c->over_10cm);
}

namespace {

std::string jsonString(const std::string& s) {
  std::string out = "\"";
  for (const char ch : s) {
    if (ch == '"' || ch == '\\') out += '\\';
    out += ch;
  }
  return out + "\"";
}

}  // namespace

JsonObject& JsonObject::add(const std::string& key, double value) {
  char buffer[32];
  if (std::isfinite(value)) std::snprintf(buffer, sizeof(buffer), "%.9g", value);
  else std::snprintf(buffer, sizeof(buffer), "null");
  entries_.push_back({key, buffer, nullptr});
  return *this;
}

JsonObject& JsonObject::add(const std::string& key, const std::string& value) {
  entries_.push_back({key, jsonString(value), nullptr});
  return *this;
}

JsonObject& JsonObject::add(const std::string& key, const JsonObject& value) {
  entries_.push_back({key, {}, std::make_shared<const JsonObject>(value)});
  return *this;
}

std::string JsonObject::str(int indent) const {
  const std::string pad(static_cast<std::size_t>(indent + 2), ' ');
  std::string out = "{";
  for (std::size_t i = 0; i < entries_.size(); ++i) {
    const Entry& e = entries_[i];
    out += (i == 0 ? "\n" : ",\n") + pad + jsonString(e.key) + ": " + (e.object ? e.object->str(indent + 2) : e.scalar);
  }
  return out + "\n" + std::string(static_cast<std::size_t>(indent), ' ') + "}";
}

JsonObject latencyJson(const LatencyStats& s) {
  JsonObject j;
  j.add("mean", s.mean()).add("p50", s.percentile(50)).add("p95", s.percentile(95)).add("max", s.percentile(100));
  j.add("n", static_cast<double>(s.count()));
  return j;
}

JsonObject accuracyJson(const Trajectory& estimate, const Trajectory& groundtruth) {
  const AteResult ate = computeAte(estimate, groundtruth);
  const AteResult sim3 = computeAte(estimate, groundtruth, 0.02, /*align_scale=*/true);
  const RpeResult rpe = computeRpe(estimate, groundtruth);
  JsonObject j;
  j.add("ate_m", ate.rmse_m).add("ate_max_m", ate.max_m).add("ate_sim3_m", sim3.rmse_m).add("sim3_scale", sim3.scale);
  j.add("rpe_trans_m", rpe.trans_rmse_m).add("rpe_rot_deg", rpe.rot_rmse_deg).add("pairs", static_cast<double>(ate.pairs));
  return j;
}

void KeyframeClouds::add(std::uint64_t id, const cv::Mat& color, const cv::Mat& depth, const CameraIntrinsics& camera,
                         const Pose& T_world_odometry) {
  entries_.push_back({id, T_world_odometry, cloudFromRgbd(color, depth, camera, Pose::Identity())});
}

PointCloud KeyframeClouds::assemble(const SlamBackend* backend) const {
  PointCloud world;
  for (const Entry& e : entries_) {
    std::optional<Pose> pose;
    if (backend != nullptr) pose = backend->keyframePose(e.id);
    const PointCloud placed = transformCloud(e.cloud_cam, pose.value_or(e.T_world_odometry));
    world.insert(world.end(), placed.begin(), placed.end());
  }
  return world;
}

std::size_t KeyframeClouds::pointCount() const {
  std::size_t n = 0;
  for (const Entry& e : entries_) n += e.cloud_cam.size();
  return n;
}

void finishMap(const std::filesystem::path& path, const PointCloud& raw, double voxel_m) {
  const Stopwatch t;
  const PointCloud voxelized = voxelDownsample(raw, voxel_m);
  const PointCloud filtered = removeStatisticalOutliers(voxelized);
  writeMap(path, filtered);
  std::printf("Map       %zu raw points -> %zu after %.0f cm voxel grid -> %zu after outlier removal (%.0f ms)\n",
              raw.size(), voxelized.size(), voxel_m * 100, filtered.size(), t.elapsedMs());
  std::printf("Map written to %s\n", path.string().c_str());
}

}  // namespace neuroslam::app
