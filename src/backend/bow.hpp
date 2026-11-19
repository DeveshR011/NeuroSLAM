#pragma once

#include <iosfwd>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

namespace neuroslam {

/// Sparse bag-of-words vector: (word id, weight) pairs sorted by word id,
/// weights TF-IDF and L1-normalized.
using BowVector = std::vector<std::pair<int, float>>;

/// L1 similarity of two normalized BoW vectors in [0, 1] (DBoW2's L1 score).
/// For non-negative, L1-normalized vectors it equals the sum over shared
/// words of the smaller weight.
double bowScore(const BowVector& a, const BowVector& b);

/// Float rows for clustering. CV_32F descriptors are returned as is; binary
/// CV_8U descriptors are unpacked to one 0/1 float per bit, so the squared L2
/// distance between unpacked rows equals the Hamming distance. One clustering
/// code path then serves ORB and SuperPoint.
cv::Mat descriptorsAsFloat(const cv::Mat& descriptors);

struct VocabularyParams {
  int branching = 10;  // k of the hierarchical k-means
  int depth = 4;       // levels; up to branching^depth words
  int kmeans_iterations = 10;
};

/// Hierarchical k-means vocabulary tree (Nister & Stewenius 2006) with
/// TF-IDF weighting, as in DBoW2. Trained once offline (neuroslam_vocab) on a
/// sequence other than the ones it is evaluated on.
class Vocabulary {
 public:
  /// `image_descriptors` holds one descriptor matrix per training image, all of
  /// the same type and width. The tree is built from all descriptors; IDF
  /// weights come from the number of images containing each word.
  static Vocabulary train(const std::vector<cv::Mat>& image_descriptors, const VocabularyParams& params = {});

  /// Binary serialization; `in`/`out` must be opened in binary mode.
  static Vocabulary load(std::istream& in);
  void save(std::ostream& out) const;

  BowVector transform(const cv::Mat& descriptors) const;

  int wordCount() const { return static_cast<int>(idf_.size()); }
  int descriptorType() const { return descriptor_type_; }

 private:
  struct Node {
    int first_child = -1;  // children are stored contiguously
    int child_count = 0;
    int word = -1;  // leaf word id, -1 for inner nodes
  };

  int lookup(const float* descriptor) const;

  std::vector<Node> nodes_;  // nodes_[0] is the root
  cv::Mat centroids_;        // one CV_32F row per node (root row unused)
  std::vector<float> idf_;   // per word
  int descriptor_type_ = -1;
};

/// Inverted-file index over BoW vectors for fast similarity queries.
class BowDatabase {
 public:
  /// Stores `bow` and returns its entry index (0, 1, 2, ...).
  int add(const BowVector& bow);

  /// Scores of all entries with index < `max_entry` that share a word with
  /// `bow`, best first.
  std::vector<std::pair<int, double>> query(const BowVector& bow, int max_entry) const;

  int size() const { return entries_; }

 private:
  std::vector<std::vector<std::pair<int, float>>> inverted_;  // word -> (entry, weight)
  int entries_ = 0;
};

}  // namespace neuroslam
