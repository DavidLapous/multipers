#pragma once

#ifndef MULTIPERS_DISABLE_AIDA_INTERFACE
#if defined(_WIN32)
#define MULTIPERS_DISABLE_AIDA_INTERFACE 1
#else
#define MULTIPERS_DISABLE_AIDA_INTERFACE 0
#endif
#endif

#if !MULTIPERS_DISABLE_AIDA_INTERFACE
#include <aida_interface.hpp>
#include <config.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace multipers {

using aida_matrix = graded_linalg::CoordGradedSparseMatrix<double, 2, int>;
using aida_summands = aida::Block_list_t<aida_matrix>;

inline aida_summands decompose_aida(aida::AIDA_functor<>& functor,
                                    const std::vector<std::pair<double, double>>& col_degrees,
                                    const std::vector<std::pair<double, double>>& row_degrees,
                                    const std::vector<std::vector<int>>& data) {
  using degree = aida_matrix::degree_type;
  auto to_degrees = [](const std::vector<std::pair<double, double>>& degrees) {
    std::vector<degree> out;
    out.reserve(degrees.size());
    for (const auto& [x, y] : degrees) out.push_back({x, y});
    return out;
  };
  aida_matrix presentation(
      static_cast<int>(col_degrees.size()), static_cast<int>(row_degrees.size()), to_degrees(col_degrees), to_degrees(row_degrees));
  presentation.assign_data(data);
  if (!functor.config.sort) {
    // AIDA checks the order of its input only in debug builds.
    using traits = graded_linalg::Degree_traits<degree>;
    auto sorted_by = [&](const auto& order) {
      return std::is_sorted(presentation.row_degrees.begin(), presentation.row_degrees.end(), order) &&
             std::is_sorted(presentation.col_degrees.begin(), presentation.col_degrees.end(), order);
    };
    if (!sorted_by(traits::lex_lambda()) && !sorted_by(traits::colex_lambda())) {
      throw std::invalid_argument(
          "AIDA with sort=False requires rows and columns sorted by one compatible linear order "
          "(lexicographic or colexicographic).");
    }
    presentation.compatibly_sorted = true;
  }
  aida_summands summands;
  functor(presentation, summands);
  return summands;
}

}  // namespace multipers
#endif
