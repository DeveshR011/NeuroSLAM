#pragma once

#include <cstddef>
#include <utility>
#include <vector>

namespace neuroslam {

/// One-to-one timestamp association, equivalent to TUM's associate.py: among
/// all pairs with |a[i] - b[j]| <= max_dt, greedily accept the closest pairs
/// first, using each index at most once. Both inputs must be sorted ascending.
/// Returns (i, j) index pairs sorted by i.
std::vector<std::pair<std::size_t, std::size_t>> associateTimestamps(const std::vector<double>& a,
                                                                     const std::vector<double>& b,
                                                                     double max_dt);

}  // namespace neuroslam
