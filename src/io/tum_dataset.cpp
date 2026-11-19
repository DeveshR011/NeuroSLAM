#include "io/tum_dataset.hpp"

#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "core/timestamps.hpp"

namespace neuroslam {
namespace {

constexpr double kMaxAssociationDt = 0.02;  // seconds, TUM default
constexpr double kDepthScale = 5000.0;      // raw units per metre, all TUM sequences

std::ifstream openOrThrow(const std::filesystem::path& file) {
  std::ifstream in(file);
  if (!in) throw std::runtime_error("cannot open " + file.string());
  return in;
}

bool isDataLine(const std::string& line) {
  const auto first = line.find_first_not_of(" \t\r");
  return first != std::string::npos && line[first] != '#';
}

}  // namespace

std::optional<CameraIntrinsics> tumIntrinsics(std::string_view sequence_name) {
  // Values from the TUM RGB-D file-format page (ROS camera_info calibration).
  CameraIntrinsics cam;
  if (sequence_name.find("freiburg1") != std::string_view::npos) {
    cam = {517.3, 516.5, 318.6, 255.3, {0.2624, -0.9531, -0.0054, 0.0026, 1.1633}};
  } else if (sequence_name.find("freiburg2") != std::string_view::npos) {
    cam = {520.9, 521.0, 325.1, 249.7, {0.2312, -0.7849, -0.0033, -0.0001, 0.9172}};
  } else if (sequence_name.find("freiburg3") != std::string_view::npos) {
    cam = {535.4, 539.2, 320.1, 247.6, {0.0, 0.0, 0.0, 0.0, 0.0}};  // already undistorted
  } else {
    return std::nullopt;
  }
  return cam;
}

std::vector<std::pair<double, std::string>> parseTumList(std::istream& in) {
  std::vector<std::pair<double, std::string>> entries;
  std::string line;
  while (std::getline(in, line)) {
    if (!isDataLine(line)) continue;
    std::istringstream fields(line);
    double t = 0.0;
    std::string path;
    if (!(fields >> t >> path)) throw std::runtime_error("malformed TUM list line: " + line);
    entries.emplace_back(t, path);
  }
  return entries;
}

Trajectory parseTumTrajectory(std::istream& in) {
  Trajectory trajectory;
  std::string line;
  while (std::getline(in, line)) {
    if (!isDataLine(line)) continue;
    std::istringstream fields(line);
    double t, tx, ty, tz, qx, qy, qz, qw;
    if (!(fields >> t >> tx >> ty >> tz >> qx >> qy >> qz >> qw)) {
      throw std::runtime_error("malformed TUM trajectory line: " + line);
    }
    StampedPose pose;
    pose.timestamp = t;
    pose.T_world_cam.linear() = Eigen::Quaterniond(qw, qx, qy, qz).normalized().toRotationMatrix();
    pose.T_world_cam.translation() = Eigen::Vector3d(tx, ty, tz);
    trajectory.push_back(pose);
  }
  return trajectory;
}

void writeTumTrajectory(std::ostream& out, const Trajectory& trajectory) {
  out << "# timestamp tx ty tz qx qy qz qw\n";
  for (const auto& [t, T] : trajectory) {
    const Eigen::Quaterniond q(T.rotation());
    const Eigen::Vector3d p = T.translation();
    out << std::fixed << std::setprecision(6) << t << std::setprecision(9) << ' ' << p.x() << ' ' << p.y()
        << ' ' << p.z() << ' ' << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w() << '\n';
  }
}

TumSequence openTumSequence(const std::filesystem::path& root) {
  TumSequence sequence;
  sequence.root = root;

  const std::string name = std::filesystem::absolute(root).lexically_normal().filename().string();
  const auto camera = tumIntrinsics(name);
  if (!camera) throw std::runtime_error("unknown TUM camera for sequence '" + name + "' (expected freiburg1/2/3)");
  sequence.camera = *camera;

  auto rgb_in = openOrThrow(root / "rgb.txt");
  auto depth_in = openOrThrow(root / "depth.txt");
  const auto rgb = parseTumList(rgb_in);
  const auto depth = parseTumList(depth_in);

  std::vector<double> rgb_t, depth_t;
  for (const auto& e : rgb) rgb_t.push_back(e.first);
  for (const auto& e : depth) depth_t.push_back(e.first);

  for (const auto& [i, j] : associateTimestamps(rgb_t, depth_t, kMaxAssociationDt)) {
    sequence.frames.push_back({rgb[i].first, rgb[i].second, depth[j].second});
  }
  if (sequence.frames.empty()) throw std::runtime_error("no rgb/depth pairs associated in " + root.string());
  return sequence;
}

RgbdFrame loadFrame(const TumSequence& sequence, std::size_t index) {
  const auto& entry = sequence.frames.at(index);
  RgbdFrame frame;
  frame.id = index;
  frame.timestamp = entry.timestamp;

  frame.color = cv::imread((sequence.root / entry.rgb).string(), cv::IMREAD_COLOR);
  const cv::Mat raw_depth = cv::imread((sequence.root / entry.depth).string(), cv::IMREAD_UNCHANGED);
  if (frame.color.empty() || raw_depth.empty() || raw_depth.type() != CV_16UC1) {
    throw std::runtime_error("failed to load frame " + std::to_string(index) + " (" + entry.rgb + ")");
  }
  cv::cvtColor(frame.color, frame.gray, cv::COLOR_BGR2GRAY);
  raw_depth.convertTo(frame.depth, CV_32F, 1.0 / kDepthScale);
  return frame;
}

}  // namespace neuroslam
