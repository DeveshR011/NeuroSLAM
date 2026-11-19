#pragma once

#include <cstddef>
#include <filesystem>
#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/camera.hpp"
#include "core/frame.hpp"
#include "core/pose.hpp"

namespace neuroslam {

/// A TUM RGB-D sequence on disk: rgb/depth image pairs associated by timestamp.
/// https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats
struct TumSequence {
  struct Entry {
    double timestamp = 0.0;  // rgb timestamp
    std::string rgb;         // paths relative to root
    std::string depth;
  };

  std::filesystem::path root;
  CameraIntrinsics camera;
  std::vector<Entry> frames;
};

/// Reads rgb.txt and depth.txt, associates them (<= 20 ms, like TUM's
/// associate.py) and picks the calibration from the directory name.
/// Throws std::runtime_error if files are missing or the camera is unknown.
TumSequence openTumSequence(const std::filesystem::path& root);

/// Loads frame `index`: grayscale image and depth converted to metres.
RgbdFrame loadFrame(const TumSequence& sequence, std::size_t index);

/// Factory calibration of the TUM Kinects, selected by "freiburg1/2/3" in the
/// sequence name. Depth images are registered to these RGB images.
std::optional<CameraIntrinsics> tumIntrinsics(std::string_view sequence_name);

/// Parses a TUM list file: "timestamp path" per line, '#' starts a comment.
std::vector<std::pair<double, std::string>> parseTumList(std::istream& in);

/// TUM trajectory format: "timestamp tx ty tz qx qy qz qw" per line, pose = T_world_cam.
Trajectory parseTumTrajectory(std::istream& in);
void writeTumTrajectory(std::ostream& out, const Trajectory& trajectory);

}  // namespace neuroslam
