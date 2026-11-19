#include <algorithm>
#include <numeric>
#include <random>

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include "features/features.hpp"
#include "features/orb.hpp"

using namespace neuroslam;

namespace {

std::vector<int> shuffledIndices(int n, std::mt19937& rng) {
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::shuffle(idx.begin(), idx.end(), rng);
  return idx;
}

}  // namespace

TEST(MatchDescriptors, RecoversPermutationOfNoisyBinaryDescriptors) {
  std::mt19937 rng(42);
  const int n = 200;
  cv::Mat a(n, 32, CV_8U);
  cv::randu(a, 0, 256);

  // b[perm[i]] = a[i] with up to 8 flipped bits.
  const auto perm = shuffledIndices(n, rng);
  cv::Mat b(n, 32, CV_8U);
  std::uniform_int_distribution<int> byte(0, 31), bit(0, 7);
  for (int i = 0; i < n; ++i) {
    a.row(i).copyTo(b.row(perm[i]));
    for (int k = 0; k < 8; ++k) b.at<uchar>(perm[i], byte(rng)) ^= static_cast<uchar>(1 << bit(rng));
  }

  const auto matches = matchDescriptors(a, b);
  EXPECT_GE(matches.size(), 195u);
  for (const auto& m : matches) EXPECT_EQ(m.trainIdx, perm[m.queryIdx]);
}

TEST(MatchDescriptors, UsesL2ForFloatDescriptors) {
  std::mt19937 rng(7);
  const int n = 100;
  cv::Mat a(n, 128, CV_32F), noise(n, 128, CV_32F);
  cv::randn(a, 0.0, 1.0);
  cv::randn(noise, 0.0, 0.05);

  const auto perm = shuffledIndices(n, rng);
  cv::Mat b(n, 128, CV_32F);
  for (int i = 0; i < n; ++i) cv::Mat(a.row(i) + noise.row(i)).copyTo(b.row(perm[i]));

  const auto matches = matchDescriptors(a, b);
  EXPECT_EQ(matches.size(), static_cast<std::size_t>(n));
  for (const auto& m : matches) EXPECT_EQ(m.trainIdx, perm[m.queryIdx]);
}

TEST(MatchDescriptors, RejectsMixedDescriptorTypes) {
  EXPECT_THROW(matchDescriptors(cv::Mat::zeros(5, 32, CV_8U), cv::Mat::zeros(5, 32, CV_32F)),
               std::invalid_argument);
}

TEST(OrbExtractor, ProducesOneBinaryDescriptorPerKeypoint) {
  cv::Mat image(480, 640, CV_8U);
  cv::randu(image, 0, 256);
  cv::GaussianBlur(image, image, cv::Size(5, 5), 1.5);

  OrbExtractor orb(500);
  const Features f = orb.extract(image);
  ASSERT_GT(f.keypoints.size(), 100u);
  EXPECT_LE(f.keypoints.size(), 500u);
  EXPECT_EQ(f.descriptors.rows, static_cast<int>(f.keypoints.size()));
  EXPECT_EQ(f.descriptors.cols, 32);
  EXPECT_EQ(f.descriptors.type(), CV_8U);
}
