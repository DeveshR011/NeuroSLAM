#include <algorithm>
#include <numbers>
#include <ostream>
#include <random>
#include <sstream>
#include <string>

#include <gtest/gtest.h>

#include "mapping/point_cloud.hpp"
#include "mapping/registration.hpp"

using namespace neuroslam;

namespace neuroslam {
// Names the method in parameterized test listings (and so in ctest).
void PrintTo(IcpMethod method, std::ostream* os) {
  *os << (method == IcpMethod::PointToPoint ? "PointToPoint" : "PointToPlane");
}
}  // namespace neuroslam

namespace {

/// Random points on three perpendicular 1 m squares meeting at the origin (a
/// floor and two walls): enough structure to fix all six degrees of freedom.
std::vector<Eigen::Vector3f> cornerPoints(int per_plane, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(0.f, 1.f);
  std::vector<Eigen::Vector3f> points;
  for (int i = 0; i < per_plane; ++i) {
    const float a = u(rng), b = u(rng);
    points.emplace_back(a, b, 0.f);
    points.emplace_back(a, 0.f, b);
    points.emplace_back(0.f, a, b);
  }
  return points;
}

}  // namespace

TEST(CloudFromRgbd, BackProjectsIntoWorldWithColour) {
  const CameraIntrinsics cam{500.0, 500.0, 2.0, 2.0, {}};
  cv::Mat color(4, 4, CV_8UC3, cv::Scalar(10, 20, 30));  // BGR
  cv::Mat depth = cv::Mat::zeros(4, 4, CV_32F);
  depth.at<float>(2, 2) = 2.0f;  // principal point -> (0, 0, 2) in the camera

  Pose T_world_cam = Pose::Identity();
  T_world_cam.translation() = Eigen::Vector3d(1.0, -1.0, 0.5);

  const PointCloud cloud = cloudFromRgbd(color, depth, cam, T_world_cam, /*stride=*/1);
  ASSERT_EQ(cloud.size(), 1u);
  EXPECT_NEAR(cloud[0].x, 1.0f, 1e-6);
  EXPECT_NEAR(cloud[0].y, -1.0f, 1e-6);
  EXPECT_NEAR(cloud[0].z, 2.5f, 1e-6);
  EXPECT_EQ(cloud[0].r, 30);
  EXPECT_EQ(cloud[0].b, 10);
}

TEST(VoxelDownsample, AveragesPointsSharingAVoxel) {
  const PointCloud cloud{
      {0.01f, 0.01f, 0.01f, 100, 0, 0},
      {0.03f, 0.03f, 0.03f, 200, 0, 0},     // same 5 cm voxel as the first
      {-0.01f, 0.01f, 0.01f, 0, 50, 0},     // negative x: a different voxel
  };
  PointCloud out = voxelDownsample(cloud, 0.05);
  ASSERT_EQ(out.size(), 2u);
  std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.x < b.x; });
  EXPECT_NEAR(out[1].x, 0.02f, 1e-6);
  EXPECT_EQ(out[1].r, 150);
  EXPECT_EQ(out[0].g, 50);
}

TEST(StatisticalOutlierRemoval, DropsIsolatedPoint) {
  std::mt19937 rng(5);
  std::normal_distribution<float> n(0.f, 0.01f);
  PointCloud cloud;
  for (int i = 0; i < 500; ++i) cloud.push_back({n(rng), n(rng), n(rng)});
  cloud.push_back({1.f, 1.f, 1.f});  // far away from the cluster

  const PointCloud out = removeStatisticalOutliers(cloud, 8, 2.0);
  EXPECT_GT(out.size(), 450u);
  EXPECT_TRUE(std::none_of(out.begin(), out.end(), [](const auto& p) { return p.x > 0.5f; }));
}

TEST(RadiusOutlierRemoval, DropsPointsWithFewNeighbours) {
  std::mt19937 rng(5);
  std::normal_distribution<float> n(0.f, 0.01f);
  PointCloud cloud;
  for (int i = 0; i < 500; ++i) cloud.push_back({n(rng), n(rng), n(rng)});
  cloud.push_back({0.5f, 0.f, 0.f});
  cloud.push_back({0.52f, 0.f, 0.f});  // a pair: each has one neighbour within 5 cm

  EXPECT_EQ(removeRadiusOutliers(cloud, 0.05, 1).size(), 502u);
  const PointCloud out = removeRadiusOutliers(cloud, 0.05, 2);
  EXPECT_EQ(out.size(), 500u);
  EXPECT_TRUE(std::none_of(out.begin(), out.end(), [](const auto& p) { return p.x > 0.4f; }));
  EXPECT_THROW(removeRadiusOutliers(cloud, 0.0, 2), std::invalid_argument);
}

TEST(EstimateNormals, PlaneNormalsFaceTheViewpoint) {
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> u(-0.5f, 0.5f);
  std::vector<Eigen::Vector3f> points;
  for (int i = 0; i < 400; ++i) points.emplace_back(u(rng), u(rng), 2.f);
  const std::vector<Eigen::Vector3f> normals = estimateNormals(points, 10, Eigen::Vector3f::Zero());
  ASSERT_EQ(normals.size(), points.size());
  for (const Eigen::Vector3f& normal : normals) EXPECT_NEAR(normal.z(), -1.f, 1e-4f);
}

class IcpRecovery : public ::testing::TestWithParam<IcpMethod> {};

TEST_P(IcpRecovery, RecoversKnownRigidMotion) {
  const std::vector<Eigen::Vector3f> target = cornerPoints(600, 11);
  Pose T_true = Pose::Identity();
  T_true.linear() =
      Eigen::AngleAxisd(5.0 * std::numbers::pi / 180.0, Eigen::Vector3d(1, 2, 3).normalized()).toRotationMatrix();
  T_true.translation() = Eigen::Vector3d(0.03, -0.02, 0.04);
  // The source is the target seen from a moved sensor: T_target_source = T_true.
  const Eigen::Isometry3f T_source_target = T_true.inverse().cast<float>();
  std::vector<Eigen::Vector3f> source;
  for (const Eigen::Vector3f& p : target) source.push_back(T_source_target * p);

  IcpTarget built(target, 10, Eigen::Vector3f(2.f, 2.f, 2.f));
  const IcpTarget icp_target = std::move(built);  // the kd-tree must survive a move
  IcpParams params;
  params.method = GetParam();
  params.max_iterations = 200;
  params.max_correspondence_m = 0.25;
  const IcpResult result = icp_target.align(source, Pose::Identity(), params);

  EXPECT_TRUE(result.converged);
  const Pose error = T_true.inverse() * result.T_target_source;
  EXPECT_LT(error.translation().norm(), 1e-3);
  EXPECT_LT(rotationAngle(error), 0.05 * std::numbers::pi / 180.0);
  EXPECT_GT(result.fitness, 0.99);
  EXPECT_LT(result.rmse_m, 1e-3);
}

INSTANTIATE_TEST_SUITE_P(Methods, IcpRecovery, ::testing::Values(IcpMethod::PointToPoint, IcpMethod::PointToPlane),
                         [](const ::testing::TestParamInfo<IcpMethod>& info) {
                           return info.param == IcpMethod::PointToPoint ? "PointToPoint" : "PointToPlane";
                         });

TEST(Icp, TooFewCorrespondencesStopUnconverged) {
  const IcpTarget target(cornerPoints(100, 1));
  const std::vector<Eigen::Vector3f> far{{5.f, 5.f, 5.f}, {6.f, 5.f, 5.f}, {5.f, 6.f, 5.f}};
  const IcpResult result = target.align(far);
  EXPECT_FALSE(result.converged);
  EXPECT_EQ(result.correspondences, 0u);
  EXPECT_TRUE(result.T_target_source.isApprox(Pose::Identity()));
  EXPECT_THROW(IcpTarget(std::vector<Eigen::Vector3f>{}), std::invalid_argument);
}

TEST(NearestDistances, DistanceToClosestReferencePoint) {
  const PointCloud reference{{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 2.f, 0.f}};
  const PointCloud query{{0.1f, 0.f, 0.f}, {1.f, 0.f, 0.5f}, {0.f, 2.f, 0.f}, {5.f, 0.f, 0.f}};
  const std::vector<float> d = nearestDistances(query, reference);
  ASSERT_EQ(d.size(), 4u);
  EXPECT_NEAR(d[0], 0.1f, 1e-6f);
  EXPECT_NEAR(d[1], 0.5f, 1e-6f);
  EXPECT_NEAR(d[2], 0.0f, 1e-6f);
  EXPECT_NEAR(d[3], 4.0f, 1e-6f);
  EXPECT_THROW(nearestDistances(query, {}), std::invalid_argument);
}

TEST(PointCloudExport, PlyHeaderAndPayloadSize) {
  const PointCloud cloud{{1, 2, 3, 4, 5, 6}, {7, 8, 9, 10, 11, 12}};
  std::ostringstream out(std::ios::binary);
  writePly(out, cloud);
  const std::string data = out.str();
  const std::string header_end = "end_header\n";
  const auto pos = data.find(header_end);
  ASSERT_NE(pos, std::string::npos);
  EXPECT_NE(data.find("element vertex 2"), std::string::npos);
  EXPECT_EQ(data.size() - (pos + header_end.size()), 2u * 15u);  // 3 floats + 3 bytes per point
}

TEST(PointCloudExport, PcdPacksRgb) {
  std::ostringstream out;
  writePcd(out, {{0.5f, 0.f, 1.f, 255, 0, 1}});
  const std::string data = out.str();
  EXPECT_NE(data.find("POINTS 1\n"), std::string::npos);
  EXPECT_NE(data.find("0.5 0 1 16711681\n"), std::string::npos);  // 0xFF0001
}
