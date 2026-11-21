#include <algorithm>
#include <numeric>
#include <random>

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include "features/features.hpp"
#include "features/matcher.hpp"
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

TEST(RatioTestMatcher, MatchesLikeMatchDescriptors) {
  cv::Mat a(50, 32, CV_8U), b;
  cv::randu(a, 0, 256);
  b = a.clone();
  const std::vector<cv::Point2f> points(50);
  RatioTestMatcher matcher;
  const auto matches = matcher.match({points, a}, {points, b});
  ASSERT_EQ(matches.size(), matchDescriptors(a, b).size());
  for (const auto& m : matches) EXPECT_EQ(m.queryIdx, m.trainIdx);
}

TEST(LightGlue, NormalizesKeypointsByHalfTheLongerSide) {
  const cv::Size size(640, 480);
  const cv::Point2f centre = normalizeKeypoint({320.f, 240.f}, size);
  EXPECT_FLOAT_EQ(centre.x, 0.f);
  EXPECT_FLOAT_EQ(centre.y, 0.f);
  const cv::Point2f corner = normalizeKeypoint({640.f, 480.f}, size);
  EXPECT_FLOAT_EQ(corner.x, 1.f);
  EXPECT_FLOAT_EQ(corner.y, 0.75f);  // the shorter axis spans [-0.75, 0.75]
  EXPECT_EQ(keypointPositions({cv::KeyPoint(1.f, 2.f, 8.f)}).front(), cv::Point2f(1.f, 2.f));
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
