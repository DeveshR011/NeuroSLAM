#include <algorithm>
#include <random>
#include <sstream>
#include <string>

#include <gtest/gtest.h>

#include "mapping/point_cloud.hpp"

using namespace neuroslam;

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
