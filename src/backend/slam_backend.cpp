#include "backend/slam_backend.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>

#include "core/frame.hpp"

namespace neuroslam {
namespace {

constexpr int kMinLandmarks = 20;

/// Disjoint-set forest for chaining pairwise matches into multi-view tracks.
class UnionFind {
 public:
  int add() {
    parent_.push_back(static_cast<int>(parent_.size()));
    return parent_.back();
  }
  int find(int x) {
    while (parent_[x] != x) x = parent_[x] = parent_[parent_[x]];
    return x;
  }
  void unite(int a, int b) { parent_[find(a)] = find(b); }

 private:
  std::vector<int> parent_;
};

}  // namespace

SlamBackend::SlamBackend(const CameraIntrinsics& camera, const Vocabulary* vocabulary, const BackendParams& params,
                         FeatureMatcher* matcher)
    : camera_(camera), vocabulary_(vocabulary), params_(params), matcher_(matcher) {}

std::optional<Pose> SlamBackend::keyframePose(std::uint64_t id) const {
  const auto it = index_of_.find(id);
  if (it == index_of_.end()) return std::nullopt;
  return keyframes_[it->second].T_world_cam;
}

Pose SlamBackend::correctedPose(std::uint64_t frame_id, const TrackResult& result) const {
  if (result.is_keyframe) {
    if (const auto own = keyframePose(frame_id)) return *own;
  }
  if (const auto ref = keyframePose(result.reference_id)) return *ref * result.T_ref_cam;
  return result.T_world_cam;
}

void SlamBackend::addKeyframe(const KeyframeInput& input) {
  if (index_of_.count(input.id)) throw std::invalid_argument("SlamBackend: duplicate keyframe id");

  Keyframe kf;
  kf.id = input.id;
  kf.timestamp = input.timestamp;
  kf.descriptors = input.features.descriptors;
  kf.pixels.reserve(input.features.keypoints.size());
  kf.depth.reserve(input.features.keypoints.size());
  for (const cv::KeyPoint& k : input.features.keypoints) {
    const double z = depthAt(input.depth, k.pt);
    kf.pixels.push_back(k.pt);
    kf.depth.push_back(z >= params_.min_depth_m && z <= params_.max_depth_m ? z : 0.0);
  }

  const int index = static_cast<int>(keyframes_.size());
  if (index == 0) {
    odometry_edge_.push_back(-1);
  } else {
    const auto ref = index_of_.find(input.reference_id);
    const int ref_index = ref != index_of_.end() ? ref->second : index - 1;
    kf.T_world_cam = keyframes_[ref_index].T_world_cam * input.T_ref_kf;
    odometry_edge_.push_back(static_cast<int>(edges_.size()));
    edges_.push_back({ref_index, index, input.T_ref_kf, false});
  }
  keyframes_.push_back(std::move(kf));
  index_of_[input.id] = index;

  if (params_.ba_window >= 2 && index >= 1) localBundleAdjustment();
  if (vocabulary_ != nullptr && params_.loop_closure) detectLoop(index);
}

std::optional<SlamBackend::KeypointMatches> SlamBackend::verifyPair(const Keyframe& older, const Keyframe& newer,
                                                                     int min_inliers) const {
  const auto matches = matcher_ ? matcher_->match({older.pixels, older.descriptors}, {newer.pixels, newer.descriptors})
                                : matchDescriptors(older.descriptors, newer.descriptors, params_.match_ratio);
  std::vector<cv::Point2f> older_px, newer_px;
  std::vector<double> older_z;
  std::vector<std::pair<int, int>> pairs;
  for (const cv::DMatch& m : matches) {
    if (older.depth[m.queryIdx] <= 0.0) continue;
    older_px.push_back(older.pixels[m.queryIdx]);
    older_z.push_back(older.depth[m.queryIdx]);
    newer_px.push_back(newer.pixels[m.trainIdx]);
    pairs.emplace_back(m.queryIdx, m.trainIdx);
  }
  PnpParams pnp = params_.pnp;
  pnp.min_inliers = min_inliers;
  const auto result = estimatePosePnp(backProject(camera_, older_px, older_z), newer_px, camera_, pnp);
  if (!result) return std::nullopt;

  KeypointMatches verified;
  verified.T_newer_older = result->T_cur_ref;
  for (int i : result->inliers) verified.keypoints.push_back(pairs[i]);
  return verified;
}

void SlamBackend::localBundleAdjustment() {
  const int newest = static_cast<int>(keyframes_.size()) - 1;
  const int first = std::max(0, newest + 1 - params_.ba_window);

  {
    const Stopwatch timer;
    for (int j = first; j < newest; ++j) {
      if (auto m = verifyPair(keyframes_[j], keyframes_[newest], params_.pnp.min_inliers)) {
        window_pairs_.push_back({j, newest, std::move(m->keypoints)});
      }
    }
    std::erase_if(window_pairs_, [&](const WindowPair& p) { return p.older < first; });
    timing_.window_matching_ms.add(timer.elapsedMs());
  }

  const Stopwatch timer;
  // Chain pairwise matches into tracks: one node per (keyframe, keypoint).
  UnionFind sets;
  std::unordered_map<std::uint64_t, int> node_of;
  std::vector<std::pair<int, int>> node_observation;  // node -> (keyframe index, keypoint)
  auto node = [&](int kf, int kp) {
    const std::uint64_t key = (static_cast<std::uint64_t>(kf) << 32) | static_cast<std::uint32_t>(kp);
    const auto [it, inserted] = node_of.try_emplace(key, 0);
    if (inserted) {
      it->second = sets.add();
      node_observation.emplace_back(kf, kp);
    }
    return it->second;
  };
  for (const WindowPair& p : window_pairs_)
    for (const auto& [a, b] : p.keypoints) sets.unite(node(p.older, a), node(p.newer, b));

  std::unordered_map<int, std::vector<int>> tracks;  // root -> nodes
  for (int n = 0; n < static_cast<int>(node_observation.size()); ++n) tracks[sets.find(n)].push_back(n);

  const int n_cams = newest - first + 1;
  std::vector<Pose> poses;
  for (int i = first; i <= newest; ++i) poses.push_back(keyframes_[i].T_world_cam);
  std::vector<bool> fixed(static_cast<std::size_t>(n_cams), false);
  fixed[0] = true;

  std::vector<Eigen::Vector3d> landmarks;
  std::vector<BaObservation> observations;
  for (auto& [root, nodes] : tracks) {
    // Sort by keyframe; a track seeing one keyframe twice is inconsistent.
    std::sort(nodes.begin(), nodes.end(),
              [&](int a, int b) { return node_observation[a].first < node_observation[b].first; });
    bool consistent = true;
    for (std::size_t i = 1; i < nodes.size(); ++i)
      consistent &= node_observation[nodes[i]].first != node_observation[nodes[i - 1]].first;
    if (!consistent) continue;

    // Initialize from the oldest observation with depth.
    std::optional<Eigen::Vector3d> p_world;
    for (int n : nodes) {
      const auto [kf, kp] = node_observation[n];
      if (keyframes_[kf].depth[kp] <= 0.0) continue;
      const Eigen::Vector3d p_cam = backProject(camera_, {keyframes_[kf].pixels[kp]}, {keyframes_[kf].depth[kp]})[0];
      p_world = keyframes_[kf].T_world_cam * p_cam;
      break;
    }
    if (!p_world) continue;

    const int landmark = static_cast<int>(landmarks.size());
    landmarks.push_back(*p_world);
    for (int n : nodes) {
      const auto [kf, kp] = node_observation[n];
      const cv::Point2f& px = keyframes_[kf].pixels[kp];
      observations.push_back({kf - first, landmark, Eigen::Vector2d(px.x, px.y), keyframes_[kf].depth[kp]});
    }
  }
  if (static_cast<int>(landmarks.size()) < kMinLandmarks) return;

  bundleAdjust(poses, fixed, landmarks, observations, camera_, params_.ba);
  for (int i = first; i <= newest; ++i) keyframes_[i].T_world_cam = poses[i - first];

  // Odometry edges inside the window now carry the refined relative motion.
  for (int i = first + 1; i <= newest; ++i) {
    PoseGraphEdge& e = edges_[odometry_edge_[i]];
    if (e.from >= first) e.T_from_to = keyframes_[e.from].T_world_cam.inverse() * keyframes_[i].T_world_cam;
  }
  timing_.bundle_adjustment_ms.add(timer.elapsedMs());
}

void SlamBackend::detectLoop(int index) {
  const Stopwatch timer;
  Keyframe& kf = keyframes_[index];
  kf.bow = vocabulary_->transform(kf.descriptors);

  // Candidates: keyframes at least loop_min_age_s older (timestamps increase with index).
  int max_entry = 0;
  while (max_entry < index && keyframes_[max_entry].timestamp <= kf.timestamp - params_.loop_min_age_s) ++max_entry;
  const auto ranked = bow_db_.query(kf.bow, max_entry);
  bow_db_.add(kf.bow);

  const double reference = index > 0 ? bowScore(kf.bow, keyframes_[index - 1].bow) : 0.0;
  std::optional<LoopClosure> best;
  int match_index = -1;
  int checked = 0;
  for (const auto& [candidate, score] : ranked) {
    if (checked == params_.loop_candidates || score < params_.loop_score_ratio * reference) break;
    ++checked;
    const auto verified = verifyPair(keyframes_[candidate], kf, params_.loop_min_inliers);
    if (!verified) continue;
    const int inliers = static_cast<int>(verified->keypoints.size());
    if (!best || inliers > best->inliers) {
      best = LoopClosure{kf.id, keyframes_[candidate].id, score, inliers, verified->T_newer_older.inverse()};
      match_index = candidate;
    }
  }
  timing_.loop_detection_ms.add(timer.elapsedMs());
  if (!best) return;

  loops_.push_back(*best);
  edges_.push_back({match_index, index, best->T_match_query, true});

  const Stopwatch graph_timer;
  std::vector<Pose> poses;
  for (const Keyframe& k : keyframes_) poses.push_back(k.T_world_cam);
  optimizePoseGraph(poses, edges_, 0, params_.pose_graph);
  for (std::size_t i = 0; i < keyframes_.size(); ++i) keyframes_[i].T_world_cam = poses[i];
  timing_.pose_graph_ms.add(graph_timer.elapsedMs());
}

}  // namespace neuroslam
