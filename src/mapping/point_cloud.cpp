#include "mapping/point_cloud.hpp"

#include <array>
#include <cmath>
#include <ostream>
#include <stdexcept>
#include <unordered_map>

#include <nanoflann.hpp>

namespace neuroslam {
namespace {

/// Exposes a PointCloud to nanoflann.
struct CloudAdaptor {
  const PointCloud& points;
  std::size_t kdtree_get_point_count() const { return points.size(); }
  float kdtree_get_pt(std::size_t i, std::size_t dim) const {
    const ColoredPoint& p = points[i];
    return dim == 0 ? p.x : (dim == 1 ? p.y : p.z);
  }
  template <class BBox>
  bool kdtree_get_bbox(BBox&) const {
    return false;
  }
};

using KdTree = nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<float, CloudAdaptor>, CloudAdaptor, 3>;

/// Packs signed voxel coordinates (21 bits each, +-1M voxels) into one key.
std::uint64_t voxelKey(std::int64_t ix, std::int64_t iy, std::int64_t iz) {
  constexpr std::int64_t kOffset = 1 << 20;
  constexpr std::uint64_t kMask = (1u << 21) - 1;
  return (static_cast<std::uint64_t>(ix + kOffset) & kMask) << 42 |
         (static_cast<std::uint64_t>(iy + kOffset) & kMask) << 21 |
         (static_cast<std::uint64_t>(iz + kOffset) & kMask);
}

}  // namespace

PointCloud cloudFromRgbd(const cv::Mat& color_bgr, const cv::Mat& depth_m, const CameraIntrinsics& camera,
                         const Pose& T_world_cam, int stride, double min_depth_m, double max_depth_m) {
  if (color_bgr.size() != depth_m.size() || color_bgr.type() != CV_8UC3 || depth_m.type() != CV_32F) {
    throw std::invalid_argument("cloudFromRgbd: expected CV_8UC3 colour and CV_32F depth of equal size");
  }
  std::vector<cv::Point2f> pixels;
  std::vector<double> depths;
  for (int v = 0; v < depth_m.rows; v += stride) {
    for (int u = 0; u < depth_m.cols; u += stride) {
      const double z = depth_m.at<float>(v, u);
      if (z < min_depth_m || z > max_depth_m) continue;
      pixels.emplace_back(static_cast<float>(u), static_cast<float>(v));
      depths.push_back(z);
    }
  }

  const auto points_cam = backProject(camera, pixels, depths);
  PointCloud cloud;
  cloud.reserve(points_cam.size());
  for (std::size_t i = 0; i < points_cam.size(); ++i) {
    const Eigen::Vector3d p = T_world_cam * points_cam[i];
    const auto& bgr = color_bgr.at<cv::Vec3b>(cvRound(pixels[i].y), cvRound(pixels[i].x));
    cloud.push_back({static_cast<float>(p.x()), static_cast<float>(p.y()), static_cast<float>(p.z()), bgr[2], bgr[1],
                     bgr[0]});
  }
  return cloud;
}

PointCloud transformCloud(const PointCloud& cloud, const Pose& T) {
  PointCloud out;
  out.reserve(cloud.size());
  for (const ColoredPoint& p : cloud) {
    const Eigen::Vector3d q = T * Eigen::Vector3d(p.x, p.y, p.z);
    out.push_back({static_cast<float>(q.x()), static_cast<float>(q.y()), static_cast<float>(q.z()), p.r, p.g, p.b});
  }
  return out;
}

PointCloud voxelDownsample(const PointCloud& cloud, double voxel_size_m) {
  if (voxel_size_m <= 0.0) throw std::invalid_argument("voxelDownsample: voxel size must be positive");
  struct Accumulator {
    double x = 0, y = 0, z = 0;
    std::uint32_t r = 0, g = 0, b = 0, n = 0;
  };
  std::unordered_map<std::uint64_t, Accumulator> voxels;
  voxels.reserve(cloud.size() / 4);
  const double inv = 1.0 / voxel_size_m;
  for (const auto& p : cloud) {
    const auto key = voxelKey(static_cast<std::int64_t>(std::floor(p.x * inv)),
                              static_cast<std::int64_t>(std::floor(p.y * inv)),
                              static_cast<std::int64_t>(std::floor(p.z * inv)));
    Accumulator& a = voxels[key];
    a.x += p.x, a.y += p.y, a.z += p.z;
    a.r += p.r, a.g += p.g, a.b += p.b;
    ++a.n;
  }

  PointCloud out;
  out.reserve(voxels.size());
  for (const auto& [key, a] : voxels) {
    const double n = a.n;
    out.push_back({static_cast<float>(a.x / n), static_cast<float>(a.y / n), static_cast<float>(a.z / n),
                   static_cast<std::uint8_t>(a.r / a.n), static_cast<std::uint8_t>(a.g / a.n),
                   static_cast<std::uint8_t>(a.b / a.n)});
  }
  return out;
}

std::vector<float> nearestDistances(const PointCloud& query, const PointCloud& reference) {
  if (reference.empty()) throw std::invalid_argument("nearestDistances: empty reference cloud");
  const CloudAdaptor adaptor{reference};
  const KdTree tree(3, adaptor, nanoflann::KDTreeSingleIndexAdaptorParams(10));
  std::vector<float> out(query.size());
  for (std::size_t i = 0; i < query.size(); ++i) {
    const std::array<float, 3> q{query[i].x, query[i].y, query[i].z};
    std::uint32_t index = 0;
    float sq_dist = 0.f;
    (void)tree.knnSearch(q.data(), 1, &index, &sq_dist);
    out[i] = std::sqrt(sq_dist);
  }
  return out;
}

PointCloud removeStatisticalOutliers(const PointCloud& cloud, int k, double std_mul) {
  if (k < 1) throw std::invalid_argument("removeStatisticalOutliers: k must be >= 1");
  if (cloud.size() <= static_cast<std::size_t>(k)) return cloud;

  const CloudAdaptor adaptor{cloud};
  const KdTree tree(3, adaptor, nanoflann::KDTreeSingleIndexAdaptorParams(10));

  // Mean distance to the k nearest neighbours, excluding the point itself.
  std::vector<double> mean_dist(cloud.size());
  std::vector<std::uint32_t> indices(k + 1);
  std::vector<float> sq_dists(k + 1);
  for (std::size_t i = 0; i < cloud.size(); ++i) {
    const std::array<float, 3> query{cloud[i].x, cloud[i].y, cloud[i].z};
    const auto found = tree.knnSearch(query.data(), k + 1, indices.data(), sq_dists.data());
    double sum = 0.0;
    for (std::size_t j = 1; j < found; ++j) sum += std::sqrt(sq_dists[j]);
    mean_dist[i] = found > 1 ? sum / static_cast<double>(found - 1) : 0.0;
  }

  double mean = 0.0, sq = 0.0;
  for (double d : mean_dist) mean += d;
  mean /= static_cast<double>(mean_dist.size());
  for (double d : mean_dist) sq += (d - mean) * (d - mean);
  const double stddev = std::sqrt(sq / static_cast<double>(mean_dist.size() - 1));
  const double threshold = mean + std_mul * stddev;

  PointCloud out;
  out.reserve(cloud.size());
  for (std::size_t i = 0; i < cloud.size(); ++i) {
    if (mean_dist[i] <= threshold) out.push_back(cloud[i]);
  }
  return out;
}

PointCloud removeRadiusOutliers(const PointCloud& cloud, double radius_m, int min_neighbors) {
  if (radius_m <= 0.0 || min_neighbors < 1) {
    throw std::invalid_argument("removeRadiusOutliers: radius and min_neighbors must be positive");
  }
  if (cloud.empty()) return cloud;
  const CloudAdaptor adaptor{cloud};
  const KdTree tree(3, adaptor, nanoflann::KDTreeSingleIndexAdaptorParams(10));
  nanoflann::SearchParameters params;
  params.sorted = false;
  const float sq_radius = static_cast<float>(radius_m * radius_m);  // L2_Simple works in squared distances
  std::vector<nanoflann::ResultItem<std::uint32_t, float>> found;
  PointCloud out;
  out.reserve(cloud.size());
  for (const ColoredPoint& p : cloud) {
    const std::array<float, 3> query{p.x, p.y, p.z};
    // The point itself is among the results.
    if (tree.radiusSearch(query.data(), sq_radius, found, params) > static_cast<std::size_t>(min_neighbors)) {
      out.push_back(p);
    }
  }
  return out;
}

void writePly(std::ostream& out, const PointCloud& cloud) {
  out << "ply\nformat binary_little_endian 1.0\n"
      << "element vertex " << cloud.size() << '\n'
      << "property float x\nproperty float y\nproperty float z\n"
      << "property uchar red\nproperty uchar green\nproperty uchar blue\n"
      << "end_header\n";
  for (const auto& p : cloud) {
    out.write(reinterpret_cast<const char*>(&p.x), 3 * sizeof(float));
    out.write(reinterpret_cast<const char*>(&p.r), 3);
  }
}

void writePcd(std::ostream& out, const PointCloud& cloud) {
  out << "# .PCD v0.7 - Point Cloud Data file format\n"
      << "VERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\n"
      << "WIDTH " << cloud.size() << "\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n"
      << "POINTS " << cloud.size() << "\nDATA ascii\n";
  for (const auto& p : cloud) {
    const std::uint32_t rgb = (std::uint32_t{p.r} << 16) | (std::uint32_t{p.g} << 8) | p.b;
    out << p.x << ' ' << p.y << ' ' << p.z << ' ' << rgb << '\n';
  }
}

}  // namespace neuroslam
