#include <sstream>

#include <gtest/gtest.h>

#include "io/tum_dataset.hpp"

using namespace neuroslam;

TEST(TumList, SkipsCommentsAndParsesEntries) {
  std::istringstream in(
      "# color images\n"
      "# timestamp filename\n"
      "1305031102.175304 rgb/1305031102.175304.png\n"
      "\n"
      "1305031102.211214 rgb/1305031102.211214.png\n");
  const auto entries = parseTumList(in);
  ASSERT_EQ(entries.size(), 2u);
  EXPECT_DOUBLE_EQ(entries[0].first, 1305031102.175304);
  EXPECT_EQ(entries[1].second, "rgb/1305031102.211214.png");
}

TEST(TumTrajectory, RoundTripsThroughText) {
  Trajectory original(2);
  original[0].timestamp = 1305031098.6659;
  original[1].timestamp = 1305031098.6758;
  original[1].T_world_cam.linear() = Eigen::AngleAxisd(0.7, Eigen::Vector3d(1, 2, 3).normalized()).toRotationMatrix();
  original[1].T_world_cam.translation() = Eigen::Vector3d(1.3563, 0.6305, -1.6380);

  std::stringstream text;
  writeTumTrajectory(text, original);
  const Trajectory parsed = parseTumTrajectory(text);

  ASSERT_EQ(parsed.size(), original.size());
  for (std::size_t i = 0; i < parsed.size(); ++i) {
    EXPECT_NEAR(parsed[i].timestamp, original[i].timestamp, 1e-6);
    EXPECT_TRUE(parsed[i].T_world_cam.isApprox(original[i].T_world_cam, 1e-8)) << "pose " << i;
  }
}

TEST(TumIntrinsics, SelectsCameraBySequenceName) {
  const auto fr1 = tumIntrinsics("rgbd_dataset_freiburg1_xyz");
  ASSERT_TRUE(fr1.has_value());
  EXPECT_DOUBLE_EQ(fr1->fx, 517.3);
  EXPECT_DOUBLE_EQ(fr1->dist[4], 1.1633);

  const auto fr3 = tumIntrinsics("rgbd_dataset_freiburg3_long_office_household");
  ASSERT_TRUE(fr3.has_value());
  EXPECT_DOUBLE_EQ(fr3->dist[0], 0.0);

  EXPECT_FALSE(tumIntrinsics("kitti_00").has_value());
}
