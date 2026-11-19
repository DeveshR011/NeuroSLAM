#include "backend/bow.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <istream>
#include <limits>
#include <numeric>
#include <ostream>
#include <stdexcept>

namespace neuroslam {
namespace {

constexpr char kMagic[8] = {'N', 'S', 'B', 'O', 'W', '0', '0', '1'};

template <typename T>
void writeRaw(std::ostream& out, const T* data, std::size_t count) {
  out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
}

template <typename T>
void readRaw(std::istream& in, T* data, std::size_t count) {
  in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
  if (!in) throw std::runtime_error("vocabulary: unexpected end of file");
}

float squaredDistance(const float* a, const float* b, int n) {
  float sum = 0.f;
  for (int i = 0; i < n; ++i) {
    const float d = a[i] - b[i];
    sum += d * d;
  }
  return sum;
}

}  // namespace

double bowScore(const BowVector& a, const BowVector& b) {
  double score = 0.0;
  auto i = a.begin();
  auto j = b.begin();
  while (i != a.end() && j != b.end()) {
    if (i->first < j->first) {
      ++i;
    } else if (j->first < i->first) {
      ++j;
    } else {
      score += std::min(i->second, j->second);
      ++i;
      ++j;
    }
  }
  return score;
}

cv::Mat descriptorsAsFloat(const cv::Mat& descriptors) {
  if (descriptors.type() == CV_32F) return descriptors;
  if (descriptors.type() != CV_8U) throw std::invalid_argument("descriptorsAsFloat: expected CV_8U or CV_32F");
  cv::Mat bits(descriptors.rows, descriptors.cols * 8, CV_32F);
  for (int r = 0; r < descriptors.rows; ++r) {
    const std::uint8_t* in = descriptors.ptr<std::uint8_t>(r);
    float* out = bits.ptr<float>(r);
    for (int c = 0; c < descriptors.cols; ++c)
      for (int b = 0; b < 8; ++b) out[c * 8 + b] = static_cast<float>((in[c] >> b) & 1);
  }
  return bits;
}

Vocabulary Vocabulary::train(const std::vector<cv::Mat>& image_descriptors, const VocabularyParams& params) {
  if (image_descriptors.empty()) throw std::invalid_argument("Vocabulary::train: no images");
  if (params.branching < 2 || params.depth < 1) throw std::invalid_argument("Vocabulary::train: bad params");

  Vocabulary vocab;
  vocab.descriptor_type_ = image_descriptors.front().type();
  std::vector<cv::Mat> float_rows;
  for (const cv::Mat& d : image_descriptors) {
    if (d.empty()) continue;
    if (d.type() != vocab.descriptor_type_) throw std::invalid_argument("Vocabulary::train: mixed descriptor types");
    float_rows.push_back(descriptorsAsFloat(d));
  }
  cv::Mat all;
  cv::vconcat(float_rows, all);
  const int dim = all.cols;

  // Breadth-first construction. Each pending node owns the rows clustered under it.
  struct Pending {
    int node;
    int level;
    std::vector<int> rows;
  };
  std::vector<Pending> queue;
  std::vector<int> all_rows(static_cast<std::size_t>(all.rows));
  std::iota(all_rows.begin(), all_rows.end(), 0);
  vocab.nodes_.push_back({});
  std::vector<cv::Mat> centroid_rows{cv::Mat::zeros(1, dim, CV_32F)};
  queue.push_back({0, 0, std::move(all_rows)});

  for (std::size_t q = 0; q < queue.size(); ++q) {
    Pending pending = std::move(queue[q]);
    const int n = static_cast<int>(pending.rows.size());
    if (pending.level == params.depth || n <= params.branching) {
      vocab.nodes_[pending.node].word = static_cast<int>(vocab.idf_.size());
      vocab.idf_.push_back(0.f);
      continue;
    }
    cv::Mat data(n, dim, CV_32F);
    for (int i = 0; i < n; ++i) all.row(pending.rows[i]).copyTo(data.row(i));
    cv::Mat labels, centers;
    cv::kmeans(data, params.branching, labels,
               cv::TermCriteria(cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS, params.kmeans_iterations, 1e-4),
               1, cv::KMEANS_PP_CENTERS, centers);

    vocab.nodes_[pending.node].first_child = static_cast<int>(vocab.nodes_.size());
    vocab.nodes_[pending.node].child_count = params.branching;
    std::vector<std::vector<int>> child_rows(static_cast<std::size_t>(params.branching));
    for (int i = 0; i < n; ++i) child_rows[labels.at<int>(i)].push_back(pending.rows[i]);
    for (int c = 0; c < params.branching; ++c) {
      const int child = static_cast<int>(vocab.nodes_.size());
      vocab.nodes_.push_back({});
      centroid_rows.push_back(centers.row(c).clone());
      queue.push_back({child, pending.level + 1, std::move(child_rows[c])});
    }
  }
  cv::vconcat(centroid_rows, vocab.centroids_);

  // IDF: log(N / n_i), n_i = training images containing word i. Words that no
  // training image reached (empty clusters) get the maximum weight log(N).
  std::vector<int> images_with_word(vocab.idf_.size(), 0);
  for (const cv::Mat& rows : float_rows) {
    std::vector<int> words;
    for (int r = 0; r < rows.rows; ++r) words.push_back(vocab.lookup(rows.ptr<float>(r)));
    std::sort(words.begin(), words.end());
    words.erase(std::unique(words.begin(), words.end()), words.end());
    for (int w : words) ++images_with_word[w];
  }
  const double n_images = static_cast<double>(float_rows.size());
  for (std::size_t w = 0; w < vocab.idf_.size(); ++w) {
    vocab.idf_[w] = static_cast<float>(std::log(n_images / std::max(images_with_word[w], 1)));
  }
  return vocab;
}

int Vocabulary::lookup(const float* descriptor) const {
  int node = 0;
  const int dim = centroids_.cols;
  while (nodes_[node].word < 0) {
    int best = nodes_[node].first_child;
    float best_d = std::numeric_limits<float>::max();
    for (int c = 0; c < nodes_[node].child_count; ++c) {
      const int child = nodes_[node].first_child + c;
      const float d = squaredDistance(descriptor, centroids_.ptr<float>(child), dim);
      if (d < best_d) best_d = d, best = child;
    }
    node = best;
  }
  return nodes_[node].word;
}

BowVector Vocabulary::transform(const cv::Mat& descriptors) const {
  if (descriptors.empty() || nodes_.empty()) return {};
  if (descriptors.type() != descriptor_type_) throw std::invalid_argument("Vocabulary: descriptor type mismatch");
  const cv::Mat rows = descriptorsAsFloat(descriptors);
  if (rows.cols != centroids_.cols) throw std::invalid_argument("Vocabulary: descriptor size mismatch");

  std::vector<int> words(static_cast<std::size_t>(rows.rows));
  for (int r = 0; r < rows.rows; ++r) words[r] = lookup(rows.ptr<float>(r));
  std::sort(words.begin(), words.end());

  BowVector bow;
  double total = 0.0;
  for (std::size_t i = 0; i < words.size();) {
    std::size_t j = i;
    while (j < words.size() && words[j] == words[i]) ++j;
    const float weight = static_cast<float>(j - i) * idf_[words[i]];  // TF (unnormalized) * IDF
    if (weight > 0.f) {
      bow.emplace_back(words[i], weight);
      total += weight;
    }
    i = j;
  }
  for (auto& entry : bow) entry.second = static_cast<float>(entry.second / total);
  return bow;
}

void Vocabulary::save(std::ostream& out) const {
  const std::int32_t header[4] = {descriptor_type_, static_cast<std::int32_t>(nodes_.size()), centroids_.cols,
                                  static_cast<std::int32_t>(idf_.size())};
  writeRaw(out, kMagic, sizeof(kMagic));
  writeRaw(out, header, 4);
  for (const Node& n : nodes_) {
    const std::int32_t fields[3] = {n.first_child, n.child_count, n.word};
    writeRaw(out, fields, 3);
  }
  for (int r = 0; r < centroids_.rows; ++r) writeRaw(out, centroids_.ptr<float>(r), centroids_.cols);
  writeRaw(out, idf_.data(), idf_.size());
  if (!out) throw std::runtime_error("vocabulary: write failed");
}

Vocabulary Vocabulary::load(std::istream& in) {
  char magic[sizeof(kMagic)];
  readRaw(in, magic, sizeof(magic));
  if (!std::equal(std::begin(magic), std::end(magic), std::begin(kMagic))) {
    throw std::runtime_error("vocabulary: not a NeuroSLAM vocabulary file");
  }
  std::int32_t header[4];
  readRaw(in, header, 4);
  Vocabulary vocab;
  vocab.descriptor_type_ = header[0];
  vocab.nodes_.resize(static_cast<std::size_t>(header[1]));
  for (Node& n : vocab.nodes_) {
    std::int32_t fields[3];
    readRaw(in, fields, 3);
    n = {fields[0], fields[1], fields[2]};
  }
  vocab.centroids_.create(header[1], header[2], CV_32F);
  for (int r = 0; r < header[1]; ++r) readRaw(in, vocab.centroids_.ptr<float>(r), static_cast<std::size_t>(header[2]));
  vocab.idf_.resize(static_cast<std::size_t>(header[3]));
  readRaw(in, vocab.idf_.data(), vocab.idf_.size());
  return vocab;
}

int BowDatabase::add(const BowVector& bow) {
  const int entry = entries_++;
  for (const auto& [word, weight] : bow) {
    if (word >= static_cast<int>(inverted_.size())) inverted_.resize(static_cast<std::size_t>(word) + 1);
    inverted_[word].emplace_back(entry, weight);
  }
  return entry;
}

std::vector<std::pair<int, double>> BowDatabase::query(const BowVector& bow, int max_entry) const {
  std::vector<double> scores(static_cast<std::size_t>(std::min(max_entry, entries_)), 0.0);
  for (const auto& [word, weight] : bow) {
    if (word >= static_cast<int>(inverted_.size())) continue;
    for (const auto& [entry, other] : inverted_[word]) {
      if (entry < static_cast<int>(scores.size())) scores[entry] += std::min(weight, other);
    }
  }
  std::vector<std::pair<int, double>> ranked;
  for (std::size_t e = 0; e < scores.size(); ++e)
    if (scores[e] > 0.0) ranked.emplace_back(static_cast<int>(e), scores[e]);
  std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
  return ranked;
}

}  // namespace neuroslam
