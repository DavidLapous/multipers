/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Loiseaux, Hannah Schreiber
 *
 *    Copyright (C) 2026 Inria
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file interface_helper_structs.h
 * @author David Loiseaux, Hannah Schreiber
 * @brief Contains helper structs for python bindings.
 */

#ifndef MP_PY_INTER_HELPER_STRUCTS_H_INCLUDED
#define MP_PY_INTER_HELPER_STRUCTS_H_INCLUDED

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <variant>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>

#include <gudhi/Simplex_tree.h>
#include <gudhi/Slicer.h>
#include <gudhi/serialization_utils.h>
#include <gudhi/Multi_persistence/utils.h>
#include <python_interfaces/construction_utils.h>

#include "interface_helpers.h"

namespace Gudhi {
namespace multi_persistence {
namespace detail {

// Bounds-only cursor for the current native slicer and generator-basis state formats.
class Native_slicer_state_cursor {
 public:
  Native_slicer_state_cursor(const char* data, std::size_t size) : current_(data), remaining_(size) {}

  const char* take(std::size_t bytes) {
    if (bytes > remaining_) throw std::runtime_error("Invalid serialized slicer state.");
    const char* start = current_;
    if (bytes != 0) current_ += bytes;
    remaining_ -= bytes;
    return start;
  }

  std::size_t read_size() {
    std::size_t count;
    std::memcpy(&count, take(sizeof(count)), sizeof(count));
    return count;
  }

  std::size_t skip_array(std::size_t width) {
    const auto count = read_size();
    if (count > remaining_ / width) throw std::runtime_error("Invalid serialized slicer state.");
    take(count * width);
    return count;
  }

  std::size_t skip_rows(std::size_t width) {
    const auto count = read_size();
    if (count > remaining_ / sizeof(std::size_t)) throw std::runtime_error("Invalid serialized slicer state.");
    for (std::size_t i = 0; i < count; ++i) skip_array(width);
    return count;
  }

  bool read_bool() {
    const bool no = false, yes = true;
    const char* start = take(sizeof(bool));
    if (std::memcmp(start, &no, sizeof(bool)) == 0) return false;
    if (std::memcmp(start, &yes, sizeof(bool)) == 0) return true;
    throw std::runtime_error("Invalid serialized slicer state.");
  }

  std::size_t remaining() const { return remaining_; }

  void finish() const {
    if (remaining_ != 0) throw std::runtime_error("Invalid serialized slicer state.");
  }

 private:
  const char* current_;
  std::size_t remaining_;
};

struct Generator_basis_data {
  using Index = std::uint32_t;
  using Grade = double;

  int degree = -1;
  std::vector<std::vector<Index>> columns;
  std::vector<std::vector<Index>> rowBoundaries;
  std::vector<std::pair<Grade, Grade>> rowGrades;  // change pair to array<Grade, 2>?
  std::vector<std::pair<Grade, Grade>> columnGrades;
  std::vector<Index> rowCellIndices;

  Generator_basis_data() = default;

  Generator_basis_data(int degree_,
                       std::vector<std::vector<Index>> columns_,
                       std::vector<std::vector<Index>> rowBoundaries_,
                       std::vector<std::pair<Grade, Grade>> rowGrades_ = {},
                       std::vector<std::pair<Grade, Grade>> columnGrades_ = {},
                       std::vector<Index> rowCellIndices_ = {})
      : degree(degree_),
        columns(std::move(columns_)),
        rowBoundaries(std::move(rowBoundaries_)),
        rowGrades(std::move(rowGrades_)),
        columnGrades(std::move(columnGrades_)),
        rowCellIndices(std::move(rowCellIndices_)) {}

  template <class GeneratorMatrix>
  Generator_basis_data(const Multi_parameter_filtered_complex& complex, int degree_, GeneratorMatrix& generatorMatrix)
      : degree(degree_),
        columns(generatorMatrix.columns.size()),
        rowBoundaries(generatorMatrix.row_indices.size()),
        rowGrades(generatorMatrix.row_grades),
        columnGrades(generatorMatrix.column_grades),
        rowCellIndices(generatorMatrix.row_indices.size()) {
    nanobind::gil_scoped_release release;
    const auto dimensions = complex.get_dimensions();
    const auto topology = complex.topology_view();
    const auto& grades = complex.grades();
    std::vector<std::size_t> degreeIndices;
    degreeIndices.reserve(dimensions.size());
    for (std::size_t i = 0; i < dimensions.size(); ++i) {
      if (dimensions[i] == degree) {
        degreeIndices.push_back(i);
      }
    }
    auto inspectGrades = [&](const auto& payload) {
      using Scalar = typename std::remove_cvref_t<decltype(payload)>::value_type;
      auto coordinate = [&](std::size_t cell, std::size_t parameter) -> Scalar {
        const auto [first, last] = complex.corner_range(static_cast<Cell_id>(cell));
        if (first == last || parameter >= grades.num_parameters)
          throw std::runtime_error("generator-basis extraction failed: original row has no matching grade.");
        const auto value = payload.at(first * grades.num_parameters + parameter);
        if (grades.encoding == Grade_encoding::Indexed) {
          if (value == -1) return std::numeric_limits<Scalar>::lowest();
          if (value == -2) return std::numeric_limits<Scalar>::max();
        }
        return value;
      };
      std::stable_sort(degreeIndices.begin(), degreeIndices.end(), [&](std::size_t a, std::size_t b) {
        const auto ay = coordinate(a, 1), by = coordinate(b, 1);
        return ay < by || (ay == by && coordinate(a, 0) < coordinate(b, 0));
      });
      auto matchesGrade = [](Scalar value, auto grade) {
        if constexpr (std::is_integral_v<Scalar>) {
          using Input = std::remove_cvref_t<decltype(grade)>;
          if constexpr (std::is_floating_point_v<Input>) {
            const auto limit = std::ldexp(Input{1}, std::numeric_limits<Scalar>::digits);
            if (!std::isfinite(grade) || std::trunc(grade) != grade || grade < -limit || grade >= limit) return false;
          }
          return value == Gudhi::python::_cast_to_int<Scalar>(
                              grade, "generator-basis extraction failed: row grade is not exactly representable.");
        } else {
          return value == grade;
        }
      };
      for (std::size_t i = 0; i < generatorMatrix.row_indices.size(); ++i) {
        const auto row_idx = static_cast<std::size_t>(generatorMatrix.row_indices[i]);
        if (row_idx >= degreeIndices.size())
          throw std::runtime_error("generator-basis extraction failed: row index out of range.");
        const auto& grade = generatorMatrix.row_grades[i];
        if (!matchesGrade(coordinate(degreeIndices[row_idx], 0), grade.first) ||
            !matchesGrade(coordinate(degreeIndices[row_idx], 1), grade.second))
          throw std::runtime_error(
              "generator-basis extraction failed: row grades do not match the original degree block.");
      }
    };
    if (grades.encoding == Grade_encoding::Indexed)
      inspectGrades(grades.grade_indices);
    else
      std::visit(inspectGrades, grades.physical_values);

    for (std::size_t i = 0; i < generatorMatrix.columns.size(); ++i) {
      columns[i].reserve(generatorMatrix.columns[i].size());
      for (const auto row_idx : generatorMatrix.columns[i]) {
        columns[i].push_back(Gudhi::python::_cast_to_int<Index>(
            row_idx, "generator-basis extraction failed: column support index does not fit into uint32."));
      }
    }

    for (std::size_t i = 0; i < generatorMatrix.row_indices.size(); ++i) {
      const auto rowIdx = static_cast<std::size_t>(generatorMatrix.row_indices[i]);
      const auto idx = degreeIndices[rowIdx];
      const auto boundary = topology.boundary(static_cast<Cell_id>(idx));
      rowBoundaries[i].reserve(boundary.size());
      for (auto value : boundary) {
        rowBoundaries[i].push_back(Gudhi::python::_cast_to_int<Index>(
            value, "generator-basis extraction failed: row boundary index does not fit into uint32."));
      }
      rowCellIndices[i] = Gudhi::python::_cast_to_int<Index>(
          idx, "generator-basis extraction failed: row cell index does not fit into uint32.");
    }
  }

  Generator_basis_data(nanobind::dict basis) {
    if (basis.is_none()) return;

    if (!basis.contains("degree") || !basis.contains("columns") || !basis.contains("row_boundaries")) {
      throw std::invalid_argument(
          "Invalid generator basis dictionary: expected keys `degree`, `columns`, and `row_boundaries`.");
    }

    bool success = nanobind::try_cast<int>(basis["degree"], degree);
    if (!success) {
      throw std::invalid_argument("_generator_basis['degree'] has to be of type int.");
    }
    success = nanobind::try_cast<std::vector<std::vector<Index>>>(basis["columns"], columns);
    if (!success) {
      throw std::invalid_argument("_generator_basis['columns'] has to be of an iterable of iterable of uint32.");
    }
    success = nanobind::try_cast<std::vector<std::vector<Index>>>(basis["row_boundaries"], rowBoundaries);
    if (!success) {
      throw std::invalid_argument("_generator_basis['row_boundaries'] has to be of an iterable of iterable of uint32.");
    }
    if (basis.contains("row_grades")) {
      success = nanobind::try_cast<std::vector<std::pair<Grade, Grade>>>(basis["row_grades"], rowGrades);
      if (!success) {
        throw std::invalid_argument("_generator_basis['row_grades'] has to be an iterable of pairs of float.");
      }
    }
    if (basis.contains("column_grades")) {
      success = nanobind::try_cast<std::vector<std::pair<Grade, Grade>>>(basis["column_grades"], columnGrades);
      if (!success) {
        throw std::invalid_argument("_generator_basis['column_grades'] has to be an iterable of pairs of float.");
      }
    }
    if (basis.contains("row_cell_indices")) {
      success = nanobind::try_cast<std::vector<std::uint32_t>>(basis["row_cell_indices"], rowCellIndices);
      if (!success) {
        throw std::invalid_argument("_generator_basis['row_cell_indices'] has to be an iterable of int.");
      }
    }
  }

  nanobind::object operator[](std::string_view key) const {
    if (key == "degree") return nanobind::cast(degree);
    if (key == "columns") return nanobind::cast(columns);
    if (key == "row_boundaries") return nanobind::cast(rowBoundaries);
    if (key == "row_grades") return nanobind::cast(rowGrades);
    if (key == "column_grades") return nanobind::cast(columnGrades);
    if (key == "row_cell_indices") return nanobind::cast(rowCellIndices);

    throw nanobind::key_error("Invalid `_GeneratorBasis` key.");
  }

  static bool is_key(std::string_view key) {
    return key == "degree" || key == "columns" || key == "row_boundaries" || key == "row_grades" ||
           key == "column_grades" || key == "row_cell_indices";
  }

  static nanobind::tuple get_keys() {
    return nanobind::make_tuple(
        "degree", "columns", "row_boundaries", "row_grades", "column_grades", "row_cell_indices");
  }

  std::vector<std::vector<Index>> expand_cycle(const std::vector<Index>& cycle) const {
    const auto activeRows = _expanded_rows(cycle);
    std::vector<std::vector<Index>> out;
    out.reserve(activeRows.size());
    for (Index row : activeRows) out.push_back(rowBoundaries[row]);
    return out;
  }

  std::vector<Index> expand_cycle_cell_ids(const std::vector<Index>& cycle) const {
    if (rowCellIndices.size() != rowBoundaries.size()) {
      throw std::runtime_error(
          "`_generator_basis` does not contain complete `row_cell_indices`; "
          "use `expand_generator_basis=False` or rebuild it with the current Multipers version.");
    }

    auto out = _expanded_rows(cycle);
    for (Index& row : out) row = rowCellIndices[row];
    std::sort(out.begin(), out.end());
    if (std::adjacent_find(out.begin(), out.end()) != out.end()) {
      throw std::runtime_error("`_generator_basis.row_cell_indices` must identify distinct source cells.");
    }
    return out;
  }

  [[nodiscard]] std::string to_str() const {
    return "_GeneratorBasis(degree=" + std::to_string(degree) + ", columns=" + std::to_string(columns.size()) +
           ", row_boundaries=" + std::to_string(rowBoundaries.size()) +
           ", row_cell_indices=" + std::to_string(rowCellIndices.size()) + ")";
  }

 private:
  std::vector<Index> _expanded_rows(const std::vector<Index>& cycle) const {
    std::unordered_set<Index> activeRows;
    for (Index generator : cycle) {
      if (generator >= columns.size())
        throw std::runtime_error("Representative cycle refers to a generator outside `_generator_basis`.");
      for (Index row : columns[generator]) {
        if (row >= rowBoundaries.size())
          throw std::runtime_error("`_generator_basis` column support refers to a row outside `row_boundaries`.");
        auto [it, inserted] = activeRows.insert(row);
        if (!inserted) activeRows.erase(it);
      }
    }
    std::vector<Index> out(activeRows.begin(), activeRows.end());
    std::sort(out.begin(), out.end());
    return out;
  }

 public:
  /**
   * @brief Serialize given value into the buffer at given pointer.
   *
   * @param value Value to serialize.
   * @param start Pointer to the start of the space in the buffer where to store the serialization.
   * @return End position of the serialization in the buffer.
   */
  friend char* serialize_value_to_char_buffer(const Generator_basis_data& value, char* start) {
    char* curr = start;
    curr = ::Gudhi::serialize_value_to_char_buffer(value.degree, curr);
    curr = ::Gudhi::serialize_value_to_char_buffer(value.columns, curr);
    curr = ::Gudhi::serialize_value_to_char_buffer(value.rowBoundaries, curr);
    curr = ::Gudhi::serialize_value_to_char_buffer(value.rowGrades, curr);
    curr = ::Gudhi::serialize_value_to_char_buffer(value.columnGrades, curr);
    curr = ::Gudhi::serialize_value_to_char_buffer(value.rowCellIndices, curr);
    return curr;
  }

  /**
   * @brief Deserialize the value from a buffer at given pointer and stores it in given value.
   *
   * @param value Value to fill with the deserialized summand.
   * @param start Pointer to the start of the space in the buffer where the serialization is stored.
   * @return End position of the serialization in the buffer.
   */
  friend const char* deserialize_value_from_char_buffer(Generator_basis_data& value, const char* start) {
    const char* curr = start;
    curr = ::Gudhi::deserialize_value_from_char_buffer(value.degree, curr);
    curr = ::Gudhi::deserialize_value_from_char_buffer(value.columns, curr);
    curr = ::Gudhi::deserialize_value_from_char_buffer(value.rowBoundaries, curr);
    curr = ::Gudhi::deserialize_value_from_char_buffer(value.rowGrades, curr);
    curr = ::Gudhi::deserialize_value_from_char_buffer(value.columnGrades, curr);
    curr = ::Gudhi::deserialize_value_from_char_buffer(value.rowCellIndices, curr);
    return curr;
  }

  /**
   * @brief Returns the serialization size of the given summand.
   */
  friend std::size_t get_serialization_size_of(const Generator_basis_data& value) {
    std::size_t size = ::Gudhi::get_serialization_size_of(value.degree);
    size += ::Gudhi::get_serialization_size_of(value.columns);
    size += ::Gudhi::get_serialization_size_of(value.rowBoundaries);
    size += ::Gudhi::get_serialization_size_of(value.rowGrades);
    size += ::Gudhi::get_serialization_size_of(value.columnGrades);
    size += ::Gudhi::get_serialization_size_of(value.rowCellIndices);
    return size;
  }
};

inline void validate_serialized_generator_basis(Native_slicer_state_cursor& cursor) {
  cursor.take(sizeof(int));
  cursor.skip_rows(sizeof(Generator_basis_data::Index));
  cursor.skip_rows(sizeof(Generator_basis_data::Index));
  cursor.skip_array(2 * sizeof(Generator_basis_data::Grade));
  cursor.skip_array(2 * sizeof(Generator_basis_data::Grade));
  cursor.skip_array(sizeof(Generator_basis_data::Index));
}

inline Generator_basis_data deserialize_gen_basis_from_python(
    nanobind::ndarray<const char, nanobind::ndim<1>, nanobind::numpy> state) {
  if (state.device_type() != nanobind::device::cpu::value || (state.size() > 1 && state.stride(0) != 1))
    throw std::invalid_argument("Invalid serialized slicer state.");
  std::vector<char> buffer(state.size());
  if (!buffer.empty()) std::memcpy(buffer.data(), state.data(), buffer.size());
  Generator_basis_data basis;
  {
    nanobind::gil_scoped_release release;
    Native_slicer_state_cursor cursor(buffer.data(), buffer.size());
    validate_serialized_generator_basis(cursor);
    cursor.finish();
    const char* end = deserialize_value_from_char_buffer(basis, buffer.data());
    if (static_cast<std::size_t>(end - buffer.data()) != buffer.size())
      throw std::runtime_error("Invalid serialized slicer state.");
  }
  return basis;
}

struct Compacted_squeezed_filtration_grid {
  using Index = std::int64_t;
  using squeezed_coordinate_remap = std::vector<std::unordered_map<Index, Index>>;

  nanobind::tuple filtrationGrid;
  std::vector<std::vector<Index>> coordinates;
  squeezed_coordinate_remap remap;

  Compacted_squeezed_filtration_grid() = default;

  Compacted_squeezed_filtration_grid(const nanobind::object& grid,
                                     const std::vector<std::vector<Index>>& usedCoordinates)
      : coordinates(usedCoordinates), remap(usedCoordinates.size()) {
    // special case of ndarray should be more efficient then general nanobind::iterable
    if (nanobind::ndarray<nanobind::ro> arr; nanobind::try_cast<nanobind::ndarray<nanobind::ro>>(grid, arr, false)) {
      if (arr.ndim() != 2) throw nanobind::type_error("Expected a 2D grid.");
      _dispatch_dtype(
          grid,
          [&]<typename U>() -> void { _get_compact_grid<U>(nanobind::ndarray<const U, nanobind::ndim<2>>(arr)); },
          []() -> void {},
          []() -> void { throw nanobind::type_error("Unsupported element type."); });
      return;
    }

    if (!nanobind::isinstance<nanobind::iterable>(grid))
      throw nanobind::type_error("Expected a grid as a 2D array or an iterable of iterables.");

    _get_compact_grid(nanobind::cast<nanobind::iterable>(grid));
  }

  template <typename T>
  T remap_squeezed_coordinate(T coordinate, std::size_t parameter) {
    if (parameter >= remap.size()) throw std::out_of_range("Parameter is out of range");
    // careful: just assumes that it will fit into T
    return static_cast<T>(remap[parameter].at(python::_cast_to_int<Index>(
        coordinate,
        "Expected integer squeezed filtration coordinates for parameter " + std::to_string(parameter) + ".")));
  }

  static std::vector<std::vector<Index>> collect_used_squeezed_coordinates(
      const Gudhi::multi_persistence::Slicer& slicer) {
    const auto numParam = slicer.get_number_of_parameters();
    std::vector<std::vector<Index>> usedCoordinates(numParam);
    {
      nanobind::gil_scoped_release release;
      const auto& grades = slicer.get_filtered_complex().grades();
      auto collect = [&](const auto& payload) {
        for (std::size_t i = 0; i < payload.size(); ++i) {
          const auto parameter = i % numParam;
          auto value = payload[i];
          if constexpr (std::is_floating_point_v<decltype(value)>) {
            if (value < -0x1p63 || value >= 0x1p63)
              throw std::runtime_error("Expected slicer integer squeezed filtration coordinates for parameter " +
                                       std::to_string(parameter) + ".");
          }
          if constexpr (std::is_same_v<decltype(value), Grade_index>) {
            if (grades.encoding == Grade_encoding::Indexed) {
              if (value == -1) value = std::numeric_limits<Grade_index>::lowest();
              if (value == -2) value = std::numeric_limits<Grade_index>::max();
            }
          }
          usedCoordinates[parameter].push_back(
              python::_cast_to_int<Index>(value,
                                          "Expected slicer integer squeezed filtration coordinates for parameter " +
                                              std::to_string(parameter) + "."));
        }
      };
      if (grades.encoding == Grade_encoding::Indexed)
        collect(grades.grade_indices);
      else
        std::visit(collect, grades.physical_values);
    }
    return usedCoordinates;
  }

  template <class Options>
  static std::vector<std::vector<Index>> collect_used_squeezed_coordinates(const Simplex_tree<Options>& simplexTree) {
    if (simplexTree.num_parameters() <= 0)
      throw std::runtime_error("Number of parameters should not be negative or zero.");
    std::size_t numParam = simplexTree.num_parameters();
    std::vector<std::vector<Index>> usedCoordinates(numParam);
    {
      nanobind::gil_scoped_release release;
      for (auto simplex_handle : simplexTree.complex_simplex_range()) {
        const auto& f = simplexTree.get_filtration_value(simplex_handle);
        for (std::size_t g = 0; g < f.num_generators(); ++g) {
          for (std::size_t p = 0; p < numParam; ++p) {
            usedCoordinates[p].push_back(python::_cast_to_int<Index>(
                f(g, p),
                "Expected simplex tree integer squeezed filtration coordinates for parameter " + std::to_string(p) +
                    "."));
          }
        }
      }
    }
    return usedCoordinates;
  }

  // Interleaved (x, y) grades of a bifiltration.
  template <typename T>
  static std::vector<std::vector<Index>> collect_used_squeezed_coordinates(const std::vector<T>& biFiltrationValues) {
    std::vector<std::vector<Index>> usedCoordinates(2);
    {
      nanobind::gil_scoped_release release;
      const std::size_t numGrades = biFiltrationValues.size() / 2;
      usedCoordinates[0].reserve(numGrades);
      usedCoordinates[1].reserve(numGrades);
      for (std::size_t i = 0; i < numGrades; ++i) {
        usedCoordinates[0].push_back(python::_cast_to_int<Index>(
            biFiltrationValues[2 * i], "Expected integer squeezed filtration coordinates for parameter 0."));
        usedCoordinates[1].push_back(python::_cast_to_int<Index>(
            biFiltrationValues[2 * i + 1], "Expected integer squeezed filtration coordinates for parameter 1."));
      }
    }
    return usedCoordinates;
  }

 private:
  static Index normalize_squeezed_index_or_sentinel(Index rawIndex, Index rowSize, std::size_t parameter) {
    if (rawIndex < 0) {
      rawIndex += rowSize;
    }
    if (rawIndex == rowSize) {
      return rawIndex;  // sentinel
    }
    if (rawIndex < 0 || rawIndex > rowSize) {
      throw std::runtime_error("Squeezed filtration coordinate is outside the filtration grid for parameter " +
                               std::to_string(parameter) + ".");
    }
    return rawIndex;
  }

  template <typename U>
  void _get_compact_grid(nanobind::ndarray<const U, nanobind::ndim<2>> grid) {
    auto view = grid.view();
    const Index rowSize = view.shape(1);

    if (view.shape(0) < coordinates.size())
      throw std::invalid_argument("Grid size and number of coordinates do not match.");

    filtrationGrid = Gudhi::python::_build_tuple(coordinates.size(), [&](std::size_t p) {
      auto& currentCoordinates = coordinates[p];
      std::ranges::sort(currentCoordinates);
      const auto uniq = std::ranges::unique(currentCoordinates);
      currentCoordinates.erase(uniq.begin(), uniq.end());

      nanobind::list selection;
      auto& m = remap[p];
      for (size_t i = 0; i < currentCoordinates.size(); ++i) {
        const Index rawIdx = currentCoordinates[i];
        const Index normalized = normalize_squeezed_index_or_sentinel(rawIdx, rowSize, p);
        m.emplace(rawIdx, i);
        if (normalized != rowSize) {
          selection.append(normalized);
        }
      }

      nanobind::object gridTmp = nanobind::cast(grid);
      auto rowTmp = gridTmp.attr("__getitem__")(p);
      return rowTmp.attr("__getitem__")(selection);
    });
  }

  void _get_compact_grid(nanobind::iterable grid) {
    if (!nanobind::hasattr(grid, "__getitem__")) throw nanobind::type_error("Grid has to support subscripting.");
    std::size_t gridSize = 0;
    if (nanobind::hasattr(grid, "__len__")) {
      gridSize = static_cast<std::size_t>(nanobind::len(grid));
    } else {
      for (auto it = grid.begin(); it != grid.end(); ++it) ++gridSize;
    }
    if (gridSize < coordinates.size()) throw std::invalid_argument("Grid size and number of coordinates do not match.");

    filtrationGrid = Gudhi::python::_build_tuple(coordinates.size(), [&](std::size_t p) {
      auto& currentCoordinates = coordinates[p];
      std::ranges::sort(currentCoordinates);
      const auto uniq = std::ranges::unique(currentCoordinates);
      currentCoordinates.erase(uniq.begin(), uniq.end());

      nanobind::list selection;
      auto& m = remap[p];
      if (!nanobind::hasattr(grid[p], "__getitem__"))
        throw nanobind::type_error("Grid rows have to support subscripting.");
      nanobind::object row = nanobind::cast(grid[p]);
      Index rowSize;
      if (nanobind::hasattr(row, "__len__"))
        rowSize = static_cast<Index>(nanobind::len(row));
      else
        rowSize = static_cast<Index>(nanobind::list(row).size());
      for (std::size_t i = 0; i < currentCoordinates.size(); ++i) {
        const Index rawIdx = currentCoordinates[i];
        const Index normalized = normalize_squeezed_index_or_sentinel(rawIdx, rowSize, p);
        m.emplace(rawIdx, i);
        if (normalized != rowSize) {
          selection.append(normalized);
        }
      }

      return row.attr("__getitem__")(selection);
    });
  }
};

template <class Boundaries, class Dimensions, typename Index>
class Representative_cycle_intersection {
 public:
  Representative_cycle_intersection(const Boundaries& boundaries,
                                    const Dimensions& dimensions,
                                    const std::unordered_set<Index>& points)
      : boundaries_(&boundaries), dimensions_(&dimensions), points_(&points), cache_(boundaries.size(), -1) {}

  bool intersects(const std::vector<Index>& cycle) {
    if (points_->empty()) {
      return false;
    }
    for (Index cell : cycle) {
      if (_cell_intersects(cell)) {
        return true;
      }
    }
    return false;
  }

  // for Generator_basis_data case, temporary
  bool dim_1_boundaries_intersects(const std::vector<std::vector<Index>>& cycle) {
    if (points_->empty()) {
      return false;
    }
    for (const auto& boundary : cycle) {
      for (Index vertex : boundary) {
        if (points_->contains(vertex)) {
          return true;
        }
      }
    }
    return false;
  }

  template <class F>
  void initialize_cache(std::size_t n, F&& get_cycle) {
    for (std::size_t i = 0; i < n; ++i) {
      intersects(std::forward<F>(get_cycle)(i));
    }
  }

 private:
  Boundaries const* boundaries_;
  Dimensions const* dimensions_;
  std::unordered_set<Index> const* points_;
  std::vector<std::int8_t> cache_;

  bool _cell_intersects(Index cell) {
    auto& cached = cache_[static_cast<std::size_t>(cell)];
    if (cached >= 0) {
      return cached != 0;
    }

    bool intersects = false;
    if ((*dimensions_)[cell] == 0) {
      intersects = points_->find(cell) != points_->end();
    } else {
      for (auto face : (*boundaries_)[cell]) {
        if (_cell_intersects(face)) {
          intersects = true;
          break;
        }
      }
    }
    cached = static_cast<std::int8_t>(intersects);
    return intersects;
  }
};

}  // namespace detail
}  // namespace multi_persistence
}  // namespace Gudhi

#endif  // MP_PY_INTER_HELPER_STRUCTS_H_INCLUDED
