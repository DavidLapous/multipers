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
#include <cstddef>
#include <stdexcept>
#include <utility>

#include "slicer_grade_dispatch.hpp"

namespace multipers {

using aida_matrix = graded_linalg::CoordGradedSparseMatrix<double, 2, int>;
using aida_summands = aida::Block_list_t<aida_matrix>;

// Decomposes the minimal presentation of `degree` stored in `slicer`. Rows are the degree-d generators
// [row_begin, row_end), indexed locally; published boundaries are strictly increasing, so shifted columns stay sorted.
inline aida_summands decompose_aida(aida::AIDA_functor<>& functor,
                                    const Gudhi::multi_persistence::Slicer& slicer,
                                    int degree) {
  if (degree < 0) throw std::runtime_error("Expected a minimal-presentation slicer.");
  if (slicer.get_number_of_parameters() != 2)
    throw std::runtime_error("Only 2-parameter minimal-presentation slicers are supported.");
  const auto dimensions = slicer.get_dimensions();
  if (!std::is_sorted(dimensions.begin(), dimensions.end()))
    throw std::runtime_error("Minimal-presentation generators must be ordered by degree.");
  const auto first_cell = [&](int dimension) {
    return static_cast<std::size_t>(std::lower_bound(dimensions.begin(), dimensions.end(), dimension) -
                                    dimensions.begin());
  };
  const std::size_t row_begin = first_cell(degree);
  const std::size_t row_end = first_cell(degree + 1);
  const std::size_t col_end = first_cell(degree + 2);
  const auto encoding = slicer.grade_view().encoding;
  auto presentation = dispatch_slicer_grades(slicer, [&]<typename T>(const auto& grades) {
    auto grade = [&](std::size_t cell) -> aida_matrix::degree_type {
      if (grades[cell].num_generators() != 1)
        throw std::runtime_error("Minimal-presentation generators must have one grade.");
      return {checked_provider_double(grades[cell](0, 0), encoding),
              checked_provider_double(grades[cell](0, 1), encoding)};
    };
    aida_matrix matrix(static_cast<int>(col_end - row_end), static_cast<int>(row_end - row_begin));
    for (std::size_t cell = row_begin; cell < row_end; ++cell) matrix.row_degrees[cell - row_begin] = grade(cell);
    for (std::size_t cell = row_end; cell < col_end; ++cell) {
      const std::size_t col = cell - row_end;
      matrix.col_degrees[col] = grade(cell);
      matrix.edit_col(static_cast<int>(col), [&](auto& column) {
        const auto faces = slicer.get_boundary(static_cast<Gudhi::multi_persistence::Cell_id>(cell));
        column.resize(faces.size());
        auto entry = column.begin();
        for (const std::size_t face : faces) {
          if (face < row_begin || face >= row_end)
            throw std::runtime_error(
                "Invalid minimal presentation slicer: relation boundaries must reference degree-d generators only.");
          if (!std::in_range<int>(face - row_begin))
            throw std::overflow_error("Relation boundary index exceeds int range.");
          *entry++ = static_cast<int>(face - row_begin);
        }
      });
    }
    return matrix;
  });
  if (!functor.config.sort) {
    // AIDA checks the order of its input only in debug builds.
    using traits = graded_linalg::Degree_traits<aida_matrix::degree_type>;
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
