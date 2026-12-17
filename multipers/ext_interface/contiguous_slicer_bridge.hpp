#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <gudhi/Slicer.h>

namespace multipers {

template <typename T>
inline double checked_provider_double(
    T value,
    Gudhi::multi_persistence::Grade_encoding encoding = Gudhi::multi_persistence::Grade_encoding::Physical) {
  if (encoding == Gudhi::multi_persistence::Grade_encoding::Indexed) {
    if (value == T(-1)) return -std::numeric_limits<double>::infinity();
    if (value == T(-2)) return std::numeric_limits<double>::infinity();
  }
  if constexpr (std::is_integral_v<T>) {
    if (value == std::numeric_limits<T>::max()) return std::numeric_limits<double>::infinity();
    if (value == std::numeric_limits<T>::lowest()) return -std::numeric_limits<double>::infinity();
    using U = std::make_unsigned_t<T>;
    const U magnitude = value < 0 ? U(0) - static_cast<U>(value) : static_cast<U>(value);
    const auto bits = std::bit_width(magnitude);
    constexpr auto precision = std::numeric_limits<double>::digits;
    if (bits > precision && (magnitude & ((U(1) << (bits - precision)) - 1)) != 0)
      throw std::invalid_argument("Integer grade is not exactly representable as float64.");
  }
  const auto result = static_cast<double>(value);
  return result;
}

template <typename T>
inline std::int64_t checked_provider_int64(
    T value,
    Gudhi::multi_persistence::Grade_encoding encoding = Gudhi::multi_persistence::Grade_encoding::Physical) {
  if (encoding == Gudhi::multi_persistence::Grade_encoding::Indexed) {
    if (value == T(-1)) return std::numeric_limits<std::int64_t>::min();
    if (value == T(-2)) return std::numeric_limits<std::int64_t>::max();
  }
  if constexpr (std::is_integral_v<T>) {
    if (value == std::numeric_limits<T>::lowest()) return std::numeric_limits<std::int64_t>::min();
    if (value == std::numeric_limits<T>::max()) return std::numeric_limits<std::int64_t>::max();
    if (!std::in_range<std::int64_t>(value)) throw std::invalid_argument("Filtration coordinate exceeds int64 range.");
  } else {
    if (value == -std::numeric_limits<T>::infinity()) return std::numeric_limits<std::int64_t>::min();
    if (value == std::numeric_limits<T>::infinity()) return std::numeric_limits<std::int64_t>::max();
    if (!std::isfinite(value) || std::trunc(value) != value || static_cast<double>(value) < -0x1p63 ||
        static_cast<double>(value) >= 0x1p63)
      throw std::invalid_argument("Filtration coordinate must be an exact int64 integer.");
  }
  return static_cast<std::int64_t>(value);
}

// Typed, immutable numerical views. Dispatch once before traversing a packed
// payload; these views never own persistence state or expand stored lifetimes.
template <typename T>
class grade_lifetime_view {
 public:
  grade_lifetime_view(Gudhi::multi_persistence::Grade_view grades, std::size_t cell) : grades_(grades), cell_(cell) {}

  std::size_t num_parameters() const { return grades_.num_parameters; }

  std::size_t num_generators() const {
    if (grades_.storage == Gudhi::multi_persistence::Lifetime_storage::OneCritical) return 1;
    return grades_.cell_corner_offsets[cell_ + 1] - grades_.cell_corner_offsets[cell_];
  }

  T operator()(std::size_t corner, std::size_t parameter) const {
    if (corner >= num_generators() || parameter >= num_parameters())
      throw std::out_of_range("Grade coordinate is outside its stored lifetime.");
    const auto first = grades_.storage == Gudhi::multi_persistence::Lifetime_storage::OneCritical
                           ? cell_
                           : grades_.cell_corner_offsets[cell_];
    const auto* values = static_cast<const T*>(grades_.values);
    return values[(first + corner) * num_parameters() + parameter];
  }

  class corner_view {
   public:
    corner_view(Gudhi::multi_persistence::Grade_view grades, std::size_t cell, std::size_t corner)
        : grades_(grades), cell_(cell), corner_(corner) {}

    std::size_t size() const { return grades_.num_parameters; }

    T operator[](std::size_t parameter) const { return grade_lifetime_view(grades_, cell_)(corner_, parameter); }

    struct iterator {
      using value_type = T;
      using difference_type = std::ptrdiff_t;
      using iterator_category = std::forward_iterator_tag;
      using pointer = void;
      using reference = T;
      const corner_view* owner;
      std::size_t parameter;

      T operator*() const { return (*owner)[parameter]; }

      iterator& operator++() {
        ++parameter;
        return *this;
      }

      iterator operator++(int) {
        auto old = *this;
        ++*this;
        return old;
      }

      bool operator==(const iterator&) const = default;
    };

    iterator begin() const { return {this, 0}; }

    iterator end() const { return {this, size()}; }

   private:
    Gudhi::multi_persistence::Grade_view grades_;
    std::size_t cell_;
    std::size_t corner_;
  };

  corner_view operator[](std::size_t corner) const { return {grades_, cell_, corner}; }

  bool is_plus_inf() const {
    if (num_generators() == 0) return true;
    if (num_generators() != 1) return false;
    for (std::size_t p = 0; p < num_parameters(); ++p) {
      const auto value = (*this)(0, p);
      if (grades_.encoding == Gudhi::multi_persistence::Grade_encoding::Indexed) {
        if (value != T(-2)) return false;
      } else if constexpr (std::is_floating_point_v<T>) {
        if (value != std::numeric_limits<T>::infinity()) return false;
      } else {
        if (value != std::numeric_limits<T>::max()) return false;
      }
    }
    return true;
  }

 private:
  Gudhi::multi_persistence::Grade_view grades_;
  std::size_t cell_;
};

template <typename T>
class grade_rows_view {
 public:
  explicit grade_rows_view(Gudhi::multi_persistence::Grade_view grades) : grades_(grades) {}

  std::size_t size() const { return grades_.cell_count; }

  grade_lifetime_view<T> operator[](std::size_t cell) const { return {grades_, cell}; }

 private:
  Gudhi::multi_persistence::Grade_view grades_;
};

// dispatch_slicer_grades, over the stored grade dtypes of this build, is in slicer_grade_dispatch.hpp.

struct packed_morphism_columns {
  const std::uint64_t* indptr = nullptr;
  const std::uint32_t* indices = nullptr;
  std::size_t indptr_size = 0;
  std::size_t indices_size = 0;
};

// Final owned buffers of a bigraded provider output, with values appended in provider order: the rows of d1 at
// `degree` (empty boundaries), the columns of d1 at degree + 1 and, if given, the columns of d2 at degree + 2, whose
// rows are the columns of d1. Grades stay writable until publish(); from_owned sorts each boundary and cancels
// repeated faces over F2.
struct packed_bigraded_output {
  Gudhi::multi_persistence::Packed_topology topology;
  std::vector<double> grades;

  template <typename Matrix>
  explicit packed_bigraded_output(const Matrix& d1, int degree, const Matrix* d2 = nullptr) {
    const auto entries = [](const Matrix& matrix) {
      std::size_t total = 0;
      for (decltype(matrix.get_num_cols()) col = 0; col < matrix.get_num_cols(); ++col)
        total += matrix.column(col).size();
      return total;
    };
    const std::size_t count = d1.row_degrees.size() + d1.get_num_cols() + (d2 ? d2->get_num_cols() : 0);
    topology.boundary_offsets.reserve(count + 1);
    topology.boundary_offsets.push_back(0);
    topology.boundary_indices.reserve(entries(d1) + (d2 ? entries(*d2) : 0));
    topology.dimensions.reserve(count);
    grades.reserve(2 * count);
    for (const auto& grade : d1.row_degrees) append(grade, degree);
    append_columns(d1, degree + 1, 0);
    if (d2) append_columns(*d2, degree + 2, static_cast<Gudhi::multi_persistence::Cell_id>(d1.get_num_rows()));
  }

  Gudhi::multi_persistence::Multi_parameter_filtered_complex publish() && {
    Gudhi::multi_persistence::Packed_grades packed;  // Float64, Physical and one-critical by default.
    packed.cell_count = topology.dimensions.size();
    packed.num_parameters = packed.cell_count ? 2 : 0;
    packed.physical_values = std::move(grades);
    return Gudhi::multi_persistence::Multi_parameter_filtered_complex::from_owned(std::move(topology),
                                                                                  std::move(packed));
  }

 private:
  template <typename Grade>
  void append(const Grade& grade, int dimension) {
    grades.push_back(grade[0]);
    grades.push_back(grade[1]);
    topology.dimensions.push_back(dimension);
    topology.boundary_offsets.push_back(topology.boundary_indices.size());
  }

  template <typename Matrix>
  void append_columns(const Matrix& matrix, int dimension, Gudhi::multi_persistence::Cell_id row_shift) {
    for (decltype(matrix.get_num_cols()) col = 0; col < matrix.get_num_cols(); ++col) {
      for (const auto row : matrix.column(col))
        topology.boundary_indices.push_back(static_cast<Gudhi::multi_persistence::Cell_id>(row) + row_shift);
      append(matrix.col_degrees[col], dimension);
    }
  }
};

template <typename T>
inline Gudhi::multi_persistence::Multi_parameter_filtered_complex build_contiguous_slicer_from_owned_output(
    const std::vector<T>& filtration_values,
    std::size_t num_parameters,
    std::vector<std::vector<std::uint32_t>>&& boundaries,
    std::vector<int>&& dimensions) {
  using namespace Gudhi::multi_persistence;
  const auto count = dimensions.size();
  if (boundaries.size() != count)
    throw std::invalid_argument("Invalid interface output: sizes of filtrations, boundaries and dimensions differ.");
  if (!count) {
    if (!filtration_values.empty())
      throw std::invalid_argument("Invalid interface output: filtration data without generators.");
    num_parameters = 0;
  } else {
    if (!num_parameters) throw std::invalid_argument("Invalid interface output: empty filtration grade.");
    if (count > std::numeric_limits<std::size_t>::max() / num_parameters ||
        filtration_values.size() != count * num_parameters)
      throw std::invalid_argument("Invalid interface output: filtration data has wrong shape.");
  }
  Packed_topology topology;
  topology.dimensions.assign(dimensions.begin(), dimensions.end());
  topology.boundary_offsets.reserve(count + 1);
  std::size_t incidences = 0;
  for (const auto& boundary : boundaries) {
    if (boundary.size() > topology.boundary_indices.max_size() - incidences)
      throw std::overflow_error("Packed boundary payload exceeds vector capacity.");
    incidences += boundary.size();
  }
  topology.boundary_indices.reserve(incidences);
  for (const auto& boundary : boundaries) {
    topology.boundary_offsets.push_back(topology.boundary_indices.size());
    topology.boundary_indices.insert(topology.boundary_indices.end(), boundary.begin(), boundary.end());
  }
  topology.boundary_offsets.push_back(topology.boundary_indices.size());
  Packed_grades grades;
  if constexpr (std::is_same_v<T, std::int32_t>)
    grades.scalar = Grade_scalar::Int32;
  else if constexpr (std::is_same_v<T, std::int64_t>)
    grades.scalar = Grade_scalar::Int64;
  else if constexpr (std::is_same_v<T, float>)
    grades.scalar = Grade_scalar::Float32;
  else {
    static_assert(std::is_same_v<T, double>);
    grades.scalar = Grade_scalar::Float64;
  }
  grades.cell_count = count;
  grades.num_parameters = num_parameters;
  grades.physical_values = filtration_values;
  return Multi_parameter_filtered_complex::from_owned(std::move(topology), std::move(grades));
}

template <typename T, typename Index>
inline Gudhi::multi_persistence::Multi_parameter_filtered_complex build_contiguous_slicer_from_output(
    const std::vector<T>& values,
    std::size_t width,
    const std::vector<std::vector<Index>>& boundaries,
    const std::vector<int>& dimensions) {
  std::vector<std::vector<std::uint32_t>> converted(boundaries.size());
  for (std::size_t cell = 0; cell < boundaries.size(); ++cell) {
    converted[cell].reserve(boundaries[cell].size());
    for (const auto face : boundaries[cell]) {
      if (!std::in_range<std::uint32_t>(face))
        throw std::invalid_argument("Invalid boundary index: exceeds uint32 range or is negative.");
      converted[cell].push_back(static_cast<std::uint32_t>(face));
    }
  }
  return build_contiguous_slicer_from_owned_output(values, width, std::move(converted), std::vector<int>(dimensions));
}

template <typename Index>
inline Gudhi::multi_persistence::Multi_parameter_filtered_complex build_contiguous_f64_slicer_from_output(
    const std::vector<double>& values,
    std::size_t width,
    const std::vector<std::vector<Index>>& boundaries,
    const std::vector<int>& dimensions) {
  return build_contiguous_slicer_from_output(values, width, boundaries, dimensions);
}

template <typename Index>
inline Gudhi::multi_persistence::Multi_parameter_filtered_complex build_contiguous_i64_slicer_from_output(
    const std::vector<std::vector<std::int64_t>>& values,
    const std::vector<std::vector<Index>>& boundaries,
    const std::vector<int>& dimensions) {
  const auto width = values.empty() ? 0 : values.front().size();
  std::vector<std::int64_t> flat;
  if (width && values.size() > flat.max_size() / width)
    throw std::overflow_error("Filtration payload exceeds vector capacity.");
  flat.reserve(values.size() * width);
  for (const auto& row : values) {
    if (row.size() != width)
      throw std::invalid_argument("Invalid interface output: inconsistent filtration grade sizes.");
    flat.insert(flat.end(), row.begin(), row.end());
  }
  return build_contiguous_slicer_from_output(flat, width, boundaries, dimensions);
}

template <typename Index>
inline Gudhi::multi_persistence::Multi_parameter_filtered_complex build_contiguous_i32_slicer_from_output(
    const std::vector<std::vector<std::int64_t>>& values,
    const std::vector<std::vector<Index>>& boundaries,
    const std::vector<int>& dimensions) {
  const auto width = values.empty() ? 0 : values.front().size();
  std::vector<std::int32_t> flat;
  if (width && values.size() > flat.max_size() / width)
    throw std::overflow_error("Filtration payload exceeds vector capacity.");
  flat.reserve(values.size() * width);
  for (const auto& row : values) {
    if (row.size() != width)
      throw std::invalid_argument("Invalid interface output: inconsistent filtration grade sizes.");
    for (const auto value : row) {
      if (!std::in_range<std::int32_t>(value))
        throw std::invalid_argument("Invalid interface output: filtration coordinate exceeds int32 range.");
      flat.push_back(static_cast<std::int32_t>(value));
    }
  }
  return build_contiguous_slicer_from_output(flat, width, boundaries, dimensions);
}

template <typename Index>
inline Gudhi::multi_persistence::Multi_parameter_filtered_complex build_contiguous_f64_slicer_from_output(
    const std::vector<std::vector<double>>& values,
    const std::vector<std::vector<Index>>& boundaries,
    const std::vector<int>& dimensions) {
  const auto width = values.empty() ? 0 : values.front().size();
  std::vector<double> flat;
  if (width && values.size() > flat.max_size() / width)
    throw std::overflow_error("Filtration payload exceeds vector capacity.");
  flat.reserve(values.size() * width);
  for (const auto& row : values) {
    if (row.size() != width)
      throw std::invalid_argument("Invalid interface output: inconsistent filtration grade sizes.");
    flat.insert(flat.end(), row.begin(), row.end());
  }
  return build_contiguous_slicer_from_output(flat, width, boundaries, dimensions);
}

template <typename Index>
inline Gudhi::multi_persistence::Multi_parameter_filtered_complex build_contiguous_f64_slicer_from_output(
    const std::vector<std::pair<double, double>>& values,
    const std::vector<std::vector<Index>>& boundaries,
    const std::vector<int>& dimensions) {
  std::vector<double> flat;
  flat.reserve(2 * values.size());
  for (const auto& row : values) {
    flat.push_back(row.first);
    flat.push_back(row.second);
  }
  return build_contiguous_slicer_from_output(flat, 2, boundaries, dimensions);
}

inline void build_slicer_from_complex(Gudhi::multi_persistence::Slicer& target,
                                      Gudhi::multi_persistence::Multi_parameter_filtered_complex& complex) {
  target.replace_complex(std::move(complex));
}

}  // namespace multipers
