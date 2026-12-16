#ifndef MP_PY_SLICER_NANOBIND_H_INCLUDED
#define MP_PY_SLICER_NANOBIND_H_INCLUDED

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/optional.h>
#include "ext_interface/nanobind_registry_helpers.hpp"
#include "gudhi/Slicer_interface.h"
#include "gudhi/Persistence_slices_interface.h"
#include "gudhi/slicer_query_bindings.h"
#include "gudhi/Module_interface.h"
#include <gudhi/Projective_cover_kernel.h>
#include <gudhi/Multi_persistence/Box.h>
#include <gudhi/Multi_persistence/filtration_value_conversions.h>
#include <gudhi/Multi_persistence/tensor_helpers.h>
#include <gudhi/hilbert_signed_measure.h>
#include <gudhi/rank_invariant.h>
#include <gudhi/multiparameter_module_approximation.h>
#include "nanobind_array_utils.hpp"

namespace mpnb {
namespace nb = nanobind;
using namespace nb::literals;
using namespace Gudhi::multi_persistence;
using namespace multipers::slicer_bindings;

inline nb::ndarray<nb::numpy, char> wrap_native_state_bytes(std::unique_ptr<char[]> buffer, std::size_t size) {
  auto* data = buffer.get();
  nb::capsule owner(data, [](void* pointer) noexcept { delete[] static_cast<char*>(pointer); });
  buffer.release();
  return nb::ndarray<nb::numpy, char>(data, {size}, owner);
}

inline void bind_generator_basis(nb::module_& module) {
  using Basis = detail::Generator_basis_data;
  using Index = Basis::Index;
  using Grade = Basis::Grade;
  nb::class_<Basis>(module, "_GeneratorBasis")
      .def(nb::init<int,
                    std::vector<std::vector<Index>>,
                    std::vector<std::vector<Index>>,
                    std::vector<std::pair<Grade, Grade>>,
                    std::vector<std::pair<Grade, Grade>>,
                    std::vector<Index>>(),
           "degree"_a,
           "columns"_a,
           "row_boundaries"_a,
           "row_grades"_a = std::vector<std::pair<Grade, Grade>>{},
           "column_grades"_a = std::vector<std::pair<Grade, Grade>>{},
           "row_cell_indices"_a = std::vector<Index>{})
      .def_prop_ro("degree", [](const Basis& value) { return value.degree; })
      .def_prop_ro("columns", [](const Basis& value) { return value.columns; })
      .def_prop_ro("row_boundaries", [](const Basis& value) { return value.rowBoundaries; })
      .def_prop_ro("row_grades", [](const Basis& value) { return value.rowGrades; })
      .def_prop_ro("column_grades", [](const Basis& value) { return value.columnGrades; })
      .def_prop_ro("row_cell_indices", [](const Basis& value) { return value.rowCellIndices; })
      .def("keys", &Basis::get_keys)
      .def("__getitem__", [](const Basis& value, const std::string& key) { return value[key]; })
      .def("__contains__", [](const Basis&, const std::string& key) { return Basis::is_key(key); })
      .def("__repr__", &Basis::to_str)
      .def("__getstate__",
           [](const Basis& value) {
             const auto size = get_serialization_size_of(value);
             auto buffer = std::make_unique<char[]>(size);
             if (serialize_value_to_char_buffer(value, buffer.get()) != buffer.get() + size)
               throw std::runtime_error("Invalid module serialization.");
             return wrap_native_state_bytes(std::move(buffer), size);
           })
      .def("__setstate__", [](Basis* value, nb::ndarray<const char, nb::ndim<1>, nb::numpy> state) {
        new (value) Basis(detail::deserialize_gen_basis_from_python(state));
      });
}

template <typename T>
std::vector<std::vector<T>> matrix_from_python(nb::handle input) {
  require_cpu(input);
  std::vector<std::vector<T>> rows;
  if (map_original_array<2>(input, [&](const auto& view) {
        rows.resize(view.shape(0));
        for (std::size_t i = 0; i < rows.size(); ++i) {
          rows[i].resize(view.shape(1));
          for (std::size_t p = 0; p < view.shape(1); ++p) rows[i][p] = checked_input_value<T>(view(i, p));
        }
      }))
    return rows;
  if (!nb::isinstance<nb::iterable>(input) || nb::isinstance<nb::str>(input))
    throw nb::type_error("Numeric inputs must be arrays or numeric iterables.");
  for (auto row : nb::borrow<nb::iterable>(input)) rows.push_back(vector_from_python<T>(row));
  return rows;
}

// Input grades keep all four dtypes even in builds with fewer stored types. Only axes need unit stride.
template <typename T, std::size_t Rank, typename... Layout>
using Grade_array = nb::ndarray<const T, nb::ndim<Rank>, nb::device::cpu, Layout...>;

template <std::size_t Rank, typename... Layout>
using Grade_input = std::variant<Grade_array<std::int32_t, Rank, Layout...>,
                                 Grade_array<std::int64_t, Rank, Layout...>,
                                 Grade_array<float, Rank, Layout...>,
                                 Grade_array<double, Rank, Layout...>>;

// One arrival of a scalar slice, decoding the integer infinities of its own scalar type. It cannot throw: the integer
// conversion only maps the sentinels and checks a range that every int64 fits.
template <typename T>
double slice_arrival(T value) {
  if constexpr (std::is_integral_v<T>)
    return detail::convert_grade<double>(value);
  else
    return value;
}

// Read one vector or one row of a batch without changing the scalar type before decoding its infinities.
inline void decode_scalar_slice(std::vector<double>& slice, const auto& values, auto... row) {
  for (std::size_t i = 0; i < slice.size(); ++i) slice[i] = slice_arrival(values(row..., i));
}

template <typename Array>
constexpr Grade_scalar input_scalar(const Array&) {
  return detail::grade_scalar<std::remove_const_t<typename Array::Scalar>>();
}

template <typename Array>
Grade_scalar explicit_barcode_scalar(const Slicer& self, const Array& array) {
  if constexpr (std::is_integral_v<std::remove_const_t<typename Array::Scalar>>) {
    const auto stored = self.grade_view().scalar;
    if (stored == Grade_scalar::Float32 || stored == Grade_scalar::Float64) return Grade_scalar::Float64;
  }
  return input_scalar(array);
}

// Barcodes read a slice in the scalar it arrived in, which need not be a stored dtype of this build.
template <typename Function>
decltype(auto) dispatch_slice_scalar(Grade_scalar scalar, Function&& function) {
  switch (scalar) {
    case Grade_scalar::Int32:
      return function.template operator()<std::int32_t>();
    case Grade_scalar::Int64:
      return function.template operator()<std::int64_t>();
    case Grade_scalar::Float32:
      return function.template operator()<float>();
    case Grade_scalar::Float64:
      break;
  }
  return function.template operator()<double>();
}

// Provenance of the current slice: the scalar in which barcodes read it, kept as `_slice_scalar` with the Python-side
// metadata. Explicit slices preserve fractional values and the appropriate infinity convention. A line push computes
// its geometric times in double and is read in the real result dtype of its line and grades.
// Copies, astype and pickles carry the scalar with the slice. A slice without provenance uses the grid or stored scalar.
inline std::optional<Grade_scalar> parse_slice_scalar(nb::handle value) {
  if (value.is_none()) return std::nullopt;
  int scalar;
  if (!nb::try_cast(value, scalar, false) || scalar < static_cast<int>(Grade_scalar::Int32) ||
      scalar > static_cast<int>(Grade_scalar::Float64))
    throw std::runtime_error("Invalid slice scalar.");
  return static_cast<Grade_scalar>(scalar);
}

inline std::optional<Grade_scalar> slice_scalar(const Slicer& self) {
  return parse_slice_scalar(nb::getattr(nb::find(&self), "_slice_scalar", nb::none()));
}

inline void set_slice_scalar(const Slicer& self, std::optional<Grade_scalar> scalar) {
  nb::find(&self).attr("_slice_scalar") =
      scalar ? nb::object(nb::int_(static_cast<int>(*scalar))) : nb::none();
}

inline void copy_slice_scalar(nb::handle source, nb::handle target) {
  target.attr("_slice_scalar") = nb::getattr(source, "_slice_scalar", nb::none());
}

// A slice scalar by its NumPy dtype name, from the Python wrappers; any of the four, stored in this build or not.
inline Grade_scalar slice_scalar_named(std::string_view name) {
  if (name == "int32") return Grade_scalar::Int32;
  if (name == "int64") return Grade_scalar::Int64;
  if (name == "float32") return Grade_scalar::Float32;
  if (name == "float64") return Grade_scalar::Float64;
  throw nb::type_error("Slice scalars are int32, int64, float32 or float64.");
}

// The scalar of a reset slice without a homogeneous decoding grid: the stored one, int32 for indexed codes.
inline Grade_scalar line_slice_scalar(const Slicer& self) {
  const auto grades = self.grade_view();
  return grades.encoding == Grade_encoding::Indexed ? Grade_scalar::Int32 : grades.scalar;
}

template <auto Compute>
Slicer& persistence_on_slice(Slicer& self, bool ignore, const std::optional<Grade_input<1>>& values) {
  if (values)
    std::visit(
        [&](const auto& array) {
          auto& slice = self.get_slice();
          if (array.shape(0) != slice.size())
            throw std::invalid_argument("Slice size must equal the stored cell count.");
          decode_scalar_slice(slice, array.view());
          set_slice_scalar(self, explicit_barcode_scalar(self, array));
        },
        *values);
  (self.*Compute)(ignore);
  return self;
}

using Grid_input = std::vector<Grade_input<1, nb::c_contig>>;

// The typed arrays own the buffers for the duration of the call, including while the GIL is released.
inline std::vector<Numeric_axis_view> grid_views(const Grid_input& grid) {
  std::vector<Numeric_axis_view> result;
  result.reserve(grid.size());
  for (const auto& axis : grid)
    result.push_back(std::visit(
        [](const auto& array) {
          return Numeric_axis_view{input_scalar(array), array.data(), array.size()};
        },
        axis));
  return result;
}

inline Complex restrict_complex_to_grid(Complex complex,
                                        std::span<const Numeric_axis_view> target,
                                        std::span<const Numeric_axis_view> retained) {
  if (complex.storage_kind() == Lifetime_storage::DegreeRips) complex = complex.materialize_corners();
  auto grades = complex.grade_view();
  if (target.size() != grades.num_parameters || retained.size() != target.size())
    throw nb::value_error("Grid dimension does not match the Slicer.");

  std::vector<std::int32_t> coordinates(grades.value_count);
  for (std::size_t p = 0; p < target.size(); ++p) {
    dispatch_grade_scalar(target[p].scalar, [&]<typename Axis>() {
      const auto axis = std::span(static_cast<const Axis*>(target[p].values), target[p].size);
      if (axis.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
          !std::is_sorted(axis.begin(), axis.end()))
        throw nb::value_error("Restriction requires ordered axes with int32 coordinates.");
      if constexpr (std::is_floating_point_v<Axis>)
        if (std::any_of(axis.begin(), axis.end(), [](Axis value) { return std::isnan(value); }))
          throw nb::value_error("Restriction axes cannot contain NaN.");

      auto ceiling = [&](auto grade) {
        if (axis.empty()) return std::int32_t{0};
        const auto it = std::lower_bound(axis.begin(), axis.end(), grade, [](Axis value, auto bound) {
          return detail::packed_storage::numeric_less(value, bound);
        });
        return static_cast<std::int32_t>(it - axis.begin());
      };
      // Map each old grid value once rather than searching per corner.
      const auto& old = retained[p];
      std::vector<std::int32_t> index_map(old.size);
      dispatch_grade_scalar(old.scalar, [&]<typename Grade>() {
        const auto* values = static_cast<const Grade*>(old.values);
        for (std::size_t i = 0; i < old.size; ++i) index_map[i] = ceiling(values[i]);
      });
      const auto positive_infinity = ceiling(std::numeric_limits<double>::infinity());
      dispatch_grade_scalar(grades, [&]<typename Code>() {
        const auto* codes = static_cast<const Code*>(grades.values);
        for (std::size_t i = p; i < coordinates.size(); i += target.size()) {
          const auto code = codes[i];
          if (code >= 0 && detail::packed_storage::numeric_less(code, static_cast<std::int64_t>(old.size)))
            coordinates[i] = index_map[static_cast<std::size_t>(code)];
          else if (code >= 0 || (grades.encoding == Grade_encoding::Indexed && code == -2))
            coordinates[i] = positive_infinity;
        }
      });
    });
  }
  grades.scalar = Grade_scalar::Int32;
  grades.encoding = Grade_encoding::Physical;
  grades.values = coordinates.data();
  grades.axis_lengths = {};
  return complex.with_grades(grades);
}

// The grid through which public line projection decodes a squeezed Slicer's grades: one-critical indexed codes, or
// the physical coordinate codes of a public grid_squeeze(). Ordinary Slicers, implicit DegreeRips grades and other
// indexed geometries keep the core projection of their stored grades (or its indexed refusal), as do its private
// callers.
inline nb::object projection_grid(const Slicer& self) {
  const auto grades = self.grade_view();
  const bool decoded = grades.encoding == Grade_encoding::Indexed ? grades.storage == Lifetime_storage::OneCritical
                                                                   : grades.storage != Lifetime_storage::DegreeRips;
  if (!decoded) return nb::none();
  return nb::getattr(nb::find(&self), "_filtration_grid", nb::none());
}

inline Complex convert_complex(const Complex& source, const Runtime_config& config) {
  auto result = source.astype(config.scalar);
  if (result.is_kcritical() == config.kcritical) return result;
  const auto topology = result.topology_view();
  return dispatch_grade_scalar(result.grade_view(), [&]<typename T>() {
    if (config.kcritical) {
      using Fil = multipers::tmp_interface::Multi_critical_filtration<T>;
      return complex_from_filtration_values(topology, physical_filtration_values<Fil>(result));
    }
    using Fil = multipers::tmp_interface::One_critical_filtration<T>;
    return complex_from_filtration_values(topology, physical_filtration_values<Fil>(result));
  });
}

template <typename T, typename U>
T checked_physical_input_value(U value) {
  constexpr auto positive = Gudhi::multi_filtration::detail::MF_T_inf<T>;
  constexpr auto negative = Gudhi::multi_filtration::detail::MF_T_m_inf<T>;
  if constexpr (std::is_signed_v<U> || std::is_floating_point_v<U>) {
    if (value == Gudhi::multi_filtration::detail::MF_T_inf<U>) return positive;
    if (value == Gudhi::multi_filtration::detail::MF_T_m_inf<U>) return negative;
  }
  const T result = checked_input_value<T>(value);
  if (result == positive || result == negative)
    throw nb::value_error("Finite grade collides with a destination infinity sentinel.");
  return result;
}

template <typename T>
T checked_python_physical_value(nb::handle input) {
  double real;
  if (!PyIndex_Check(input.ptr()) && nb::try_cast(input, real) && std::isinf(real))
    return real > 0 ? Gudhi::multi_filtration::detail::MF_T_inf<T> : Gudhi::multi_filtration::detail::MF_T_m_inf<T>;
  const T result = checked_python_value<T>(input);
  if (result == Gudhi::multi_filtration::detail::MF_T_inf<T> ||
      result == Gudhi::multi_filtration::detail::MF_T_m_inf<T>)
    throw nb::value_error("Finite grade collides with a destination infinity sentinel.");
  return result;
}

// emptyRowIsDefault (internal, one-critical constructor rows, #68 contract): an empty iterable row is the default grade,
// +inf on every parameter, and the width is inferred from the nonempty rows. Empty rows read before the width is known
// are only counted, then materialized once that width is known.
template <bool emptyRowIsDefault = false, typename T>
std::pair<std::size_t, std::optional<std::size_t>> append_physical_rows(nb::handle input, std::vector<T>& values) {
  require_cpu(input);
  std::size_t matrix_rows = 0, matrix_width = 0;
  if (map_original_array<2>(input, [&](const auto& view) {
        matrix_rows = view.shape(0);
        matrix_width = view.shape(1);
        const auto begin = values.size();
        if (matrix_rows && matrix_width > (values.max_size() - begin) / matrix_rows)
          throw std::overflow_error("Grade payload exceeds vector capacity.");
        values.resize(begin + matrix_rows * matrix_width);
        for (std::size_t row = 0; row < matrix_rows; ++row)
          for (std::size_t p = 0; p < matrix_width; ++p)
            values[begin + row * matrix_width + p] = checked_physical_input_value<T>(view(row, p));
      }))
    return {matrix_rows, matrix_width};
  if (!nb::isinstance<nb::iterable>(input) || nb::isinstance<nb::str>(input))
    throw nb::type_error("Grade inputs must be arrays or numeric iterables.");
  std::size_t rows = 0, pendingEmptyRows = 0;
  std::optional<std::size_t> width;
  [[maybe_unused]] const auto start = values.size();
  for (auto row : nb::borrow<nb::iterable>(input)) {
    require_cpu(row);
    const auto begin = values.size();
    if (!map_original_array<1>(row, [&](const auto& view) {
          if (view.shape(0) > values.max_size() - values.size())
            throw std::overflow_error("Grade payload exceeds vector capacity.");
          for (std::size_t p = 0; p < view.shape(0); ++p) values.push_back(checked_physical_input_value<T>(view(p)));
        })) {
      if (!nb::isinstance<nb::iterable>(row) || nb::isinstance<nb::str>(row))
        throw nb::type_error("Grade rows must be arrays or numeric iterables.");
      for (auto value : nb::borrow<nb::iterable>(row)) values.push_back(checked_python_physical_value<T>(value));
    }
    const auto count = values.size() - begin;
    if constexpr (emptyRowIsDefault) {
      constexpr auto inf = Gudhi::multi_filtration::detail::MF_T_inf<T>;
      if (count == 0) {
        ++rows;
        if (width)
          values.insert(values.end(), *width, inf);
        else
          ++pendingEmptyRows;
        continue;
      }
      if (!width && pendingEmptyRows) {
        if (pendingEmptyRows > (values.max_size() - values.size()) / count)
          throw std::overflow_error("Grade payload exceeds vector capacity.");
        values.insert(values.begin() + start, pendingEmptyRows * count, inf);
      }
    }
    if (width && *width != count) throw std::invalid_argument("Grade row widths must agree.");
    width = count;
    ++rows;
  }
  return {rows, width};
}

template <typename T>
Packed_grades physical_rows_from_python(nb::handle input) {
  Packed_grades grades;
  grades.scalar = detail::grade_scalar<T>();
  grades.storage = Lifetime_storage::OneCritical;
  std::vector<T> values;
  const auto [rows, width] = append_physical_rows<true>(input, values);
  grades.cell_count = rows;
  grades.num_parameters = rows ? width.value_or(0) : 0;
  grades.physical_values = std::move(values);
  return grades;
}

inline Complex complex_from_rows(nb::handle maps,
                                 nb::handle dimensions,
                                 nb::handle filtrations,
                                 const Runtime_config& config) {
  require_cpu(maps);
  require_cpu(dimensions);
  require_cpu(filtrations);
  const auto boundaries = matrix_from_python<Cell_id>(maps);
  const auto dims = vector_from_python<Chain_dimension>(dimensions);
  return dispatch_grade_scalar(config.scalar, [&]<typename T>() {
    if (boundaries.size() != dims.size())
      throw std::invalid_argument("Boundary, dimension and lifetime counts must agree.");
    Packed_topology topology;
    topology.dimensions = dims;
    topology.boundary_offsets.reserve(boundaries.size() + 1);
    std::size_t incidence_count = 0;
    for (const auto& boundary : boundaries) {
      if (boundary.size() > topology.boundary_indices.max_size() - incidence_count)
        throw std::overflow_error("Packed boundary payload exceeds vector capacity.");
      incidence_count += boundary.size();
    }
    topology.boundary_indices.reserve(incidence_count);
    for (const auto& boundary : boundaries) {
      topology.boundary_offsets.push_back(topology.boundary_indices.size());
      topology.boundary_indices.insert(topology.boundary_indices.end(), boundary.begin(), boundary.end());
    }
    topology.boundary_offsets.push_back(topology.boundary_indices.size());
    Packed_grades grades;
    if (!config.kcritical) {
      grades = physical_rows_from_python<T>(filtrations);
    } else {
      grades.scalar = detail::grade_scalar<T>();
      grades.storage = Lifetime_storage::MultiCritical;
      grades.is_kcritical = true;
      grades.cell_corner_offsets.push_back(0);
      std::vector<T> values;
      std::optional<std::size_t> width;
      std::size_t corners = 0;
      for (auto cell : nb::borrow<nb::iterable>(filtrations)) {
        nb::ndarray<nb::ro> array;
        if (nb::try_cast(cell, array, false) && array.ndim() != 2)
          throw std::invalid_argument("Multicritical grades must be two-dimensional.");
        const auto [rows, current_width] = append_physical_rows(cell, values);
        if (current_width) {
          if (width && *width != *current_width)
            throw std::invalid_argument("Filtration values must have a common parameter count.");
          width = current_width;
        }
        if (rows > std::numeric_limits<std::size_t>::max() - corners)
          throw std::overflow_error("Corner count overflows size_t.");
        corners += rows;
        grades.cell_corner_offsets.push_back(corners);
        ++grades.cell_count;
      }
      grades.num_parameters = grades.cell_count ? width.value_or(0) : 0;
      grades.physical_values = std::move(values);
    }
    if (grades.cell_count != dims.size())
      throw std::invalid_argument("Boundary, dimension and lifetime counts must agree.");
    return Complex::from_owned(std::move(topology), std::move(grades));
  });
}

template <typename... Descriptors>
Complex complex_from_tree(nb::handle input,
                          const Runtime_config& config,
                          multipers::nanobind_helpers::type_list<Descriptors...>) {
  std::optional<Complex> result;
  (
      [&] {
        using Wrapper = multipers::nanobind_helpers::simplextree_wrapper_t<Descriptors>;
        if (result || !nb::isinstance<Wrapper>(input)) return;
        auto& wrapper = nb::cast<Wrapper&>(input);
        nb::gil_scoped_release release;
        result.emplace(build_complex_from_simplex_tree<typename Descriptors::filtration_type>(wrapper));
      }(),
      ...);
  if (!result) throw nb::type_error("Unsupported argument type for Slicer constructor.");
  return convert_complex(*result, config);
}

inline Runtime_config config_from_kwargs(const nb::dict& kwargs, const Runtime_config& defaults = {}) {
  auto get = [&](const char* key, nb::object fallback) -> nb::object {
    return kwargs.contains(key) ? nb::borrow<nb::object>(kwargs[key]) : fallback;
  };
  const auto& row = *defaults.backend;
  return parse_config(nb::cast<bool>(get("is_vineyard", nb::bool_(row.vineyard))),
                      nb::cast<bool>(get("is_k_critical", nb::bool_(defaults.kcritical))),
                      get("dtype", scalar_name(defaults.scalar)),
                      nb::cast<std::optional<std::string>>(get("col", column_name(row))),
                      nb::cast<std::string>(get("pers_backend", text(row.name))),
                      nb::cast<std::string>(get("filtration_container", nb::str(defaults.container.c_str()))));
}

inline void mark_presentation(Slicer& slicer, int degree, bool minimal, bool resolution = false) {
  auto object = nb::find(&slicer);
  if (!minimal || degree >= 0) object.attr("_pres_degree") = degree;
  object.attr("_is_minpres") = degree >= 0 && minimal;
  object.attr("_is_minres") = degree >= 0 && minimal && resolution;
}

template <typename T>
inline nb::tuple barcode_to_python(const Slicer::Multi_dimensional_flat_barcode<T>& barcode) {
  return multipers::nanobind_utils::tuple_from_size(barcode.size(), [&](std::size_t degree) -> nb::object {
    std::vector<T> values;
    values.reserve(barcode[degree].size() * 2);
    for (const auto& bar : barcode[degree]) {
      values.push_back(bar[0]);
      values.push_back(bar[1]);
    }
    return nb::cast(multipers::nanobind_utils::owned_array<T>(std::move(values), {barcode[degree].size(), 2}));
  });
}

inline nb::tuple constructor_arguments(nb::args args, nb::kwargs kwargs) {
  nb::dict remaining;
  for (auto item : kwargs) {
    const auto name = nb::cast<std::string>(item.first);
    if (name != "is_vineyard" && name != "is_k_critical" && name != "dtype" && name != "col" &&
        name != "pers_backend" && name != "filtration_container")
      remaining[item.first] = item.second;
  }
  std::vector<nb::object> values;
  auto arguments = [&](std::initializer_list<const char*> names, std::size_t required) {
    if (args.size() > names.size()) throw nb::type_error("Too many Slicer constructor arguments.");
    std::size_t index = 0;
    for (const auto* name : names) {
      if (index < args.size()) {
        if (remaining.contains(name)) throw nb::type_error("Duplicate Slicer constructor argument.");
        values.push_back(nb::borrow<nb::object>(args[index]));
      } else if (remaining.contains(name)) {
        values.push_back(nb::borrow<nb::object>(remaining[name]));
        remaining.attr("pop")(name);
      } else if (index < required) {
        throw nb::type_error("Missing required Slicer constructor argument.");
      } else {
        values.push_back(nb::bool_(false));
      }
      ++index;
    }
  };
  if (remaining.contains("path") || (args.size() && nb::isinstance<nb::str>(args[0]))) {
    arguments({"path", "shift_dimension", "is_rivet_compatible", "is_reversed"}, 2);
  } else if (remaining.contains("generator_maps") || remaining.contains("generator_dimensions") ||
             remaining.contains("filtration_values")) {
    arguments({"generator_maps", "generator_dimensions", "filtration_values"}, 3);
  } else {
    for (auto value : args) values.push_back(nb::borrow<nb::object>(value));
  }
  if (!remaining.empty()) throw nb::type_error("Unexpected Slicer constructor keyword argument.");
  return multipers::nanobind_utils::tuple_from_size(values.size(), [&](std::size_t i) { return values[i]; });
}

inline nb::object construct_complex(nb::tuple args, std::optional<Complex>& complex, const Runtime_config& config) {
  nb::object source = nb::none();
  if (!args.size() || (args.size() == 1 && args[0].is_none())) {
    Packed_topology topology;
    topology.boundary_offsets = {0};
    Packed_grades grades;
    grades.scalar = config.scalar;
    grades.is_kcritical = config.kcritical;
    grades.storage = config.kcritical ? Lifetime_storage::MultiCritical : Lifetime_storage::OneCritical;
    dispatch_grade_scalar(config.scalar, [&]<typename T>() { grades.physical_values = std::vector<T>{}; });
    if (config.kcritical) grades.cell_corner_offsets = {0};
    complex = Complex::from_owned(std::move(topology), std::move(grades));
  } else if (nb::isinstance<nb::str>(args[0])) {
    const auto path = nb::cast<std::string>(args[0]);
    const int shift = args.size() > 1 ? nb::cast<int>(args[1]) : 0;
    const bool rivet = args.size() > 2 ? nb::cast<bool>(args[2]) : false;
    const bool reverse = args.size() > 3 ? nb::cast<bool>(args[3]) : false;
    nb::gil_scoped_release release;
    complex =
        build_complex_from_scc_file(path,
                                    config.scalar,
                                    config.kcritical ? Lifetime_storage::MultiCritical : Lifetime_storage::OneCritical,
                                    rivet,
                                    reverse,
                                    shift);
  } else if (args.size() == 1 && nb::isinstance<Slicer>(args[0])) {
    source = nb::borrow<nb::object>(args[0]);
    complex = convert_complex(nb::cast<const Slicer&>(source).get_filtered_complex(), config);
  } else if (args.size() == 1) {
    source = nb::borrow<nb::object>(args[0]);
    complex = complex_from_tree(source, config, multipers::nanobind_helpers::SimplexTreeDescriptorList{});
  } else if (args.size() == 2) {
    const auto shape = vector_from_python<unsigned int>(args[1]);
    complex = dispatch_grade_scalar(config.scalar, [&]<typename T>() {
      using Fil = multipers::tmp_interface::One_critical_filtration<T>;
      std::vector<T> flat;
      const auto [count, width] = append_physical_rows(args[0], flat);
      std::vector<Fil> values;
      values.reserve(count);
      for (std::size_t row = 0; row < count; ++row)
        values.emplace_back(flat.begin() + row * *width, flat.begin() + (row + 1) * *width, *width);
      return build_complex_from_bitmap(values, shape);
    });
    complex = convert_complex(*complex, config);
  } else if (args.size() == 3)
    complex = complex_from_rows(args[0], args[1], args[2], config);
  else
    throw nb::type_error("Unsupported Slicer constructor arguments.");
  return source;
}

inline void bind_slicer(nb::module_& module) {
  static constexpr PyType_Slot slots[] = {{82, nullptr}, {0, nullptr}};
  auto cls = nb::class_<Slicer>(module, "Slicer", nb::dynamic_attr(), nb::type_slots(slots));
  cls.def("__init__",
          [](Slicer* self, nb::args args, nb::kwargs kwargs) {
            const auto defaults = args.size() == 1 && nb::isinstance<Slicer>(args[0])
                                      ? instance_config(nb::cast<const Slicer&>(args[0]))
                                      : Runtime_config{};
            const auto config = config_from_kwargs(kwargs, defaults);
            std::optional<Complex> complex;
            const auto source = construct_complex(constructor_arguments(args, kwargs), complex, config);
            new (self) Slicer(std::move(*complex), config.factory());
            auto object = nb::find(self);
            // Native property setters need a constructed instance, including on exception cleanup.
            nb::inst_mark_ready(object);
            const bool slicer_source = !source.is_none() && nb::isinstance<Slicer>(source);
            if (slicer_source) self->set_slice(nb::cast<const Slicer&>(source).get_slice());
            initialize_metadata(object, config);
            if (!source.is_none()) copy_metadata(source, object);
            object.attr("_filtration_container") = config.container;
            if (slicer_source)
              copy_slice_scalar(source, object);
            else
              set_slice_scalar(*self, std::nullopt);
          })
      .def("__len__", &Slicer::get_number_of_cycle_generators)
      .def("__eq__",
           [](const Slicer& a, nb::handle b) -> nb::object {
             if (!nb::isinstance<Slicer>(b)) return nb::borrow<nb::object>(Py_NotImplemented);
             return nb::bool_(a == nb::cast<const Slicer&>(b));
           })
      .def_prop_ro("num_generators", &Slicer::get_number_of_cycle_generators)
      .def_prop_ro("num_parameters", &Slicer::get_number_of_parameters)
      .def_prop_ro("dimension",
                   [](const Slicer& self) -> nb::object {
                     if (!self.get_number_of_cycle_generators())
                       return nb::float_(-std::numeric_limits<double>::infinity());
                     return nb::int_(self.get_max_dimension());
                   })
      .def_prop_ro("dtype",
                   [](const Slicer& self) {
                     return multipers::nanobind_utils::numpy_dtype_type(
                         multipers::stored_grades::name(self.grade_view().scalar));
                   })
      .def_prop_ro("col_type", [](const Slicer& self) { return column_name(backend_row(self)); })
      .def_prop_ro("pers_backend", [](const Slicer& self) { return text(backend_row(self).name); })
      .def_prop_ro("is_vine", [](const Slicer& self) { return self.is_vineyard(); })
      .def_prop_ro("is_kcritical", [](const Slicer& self) { return self.get_filtered_complex().is_kcritical(); })
      .def_prop_ro("_grade_encoding",
                   [](const Slicer& self) {
                     return self.grade_view().encoding == Grade_encoding::Indexed ? "indexed" : "physical";
                   })
      .def_prop_ro("filtration_container", [](const Slicer& self) { return instance_config(self).container; })
      .def_prop_ro("ftype", [](const Slicer& self) { return instance_config(self).container; })
      .def_prop_rw(
          "filtration_grid",
          [](const Slicer& self) -> nb::object {
            auto object = nb::find(&self);
            return nb::hasattr(object, "_filtration_grid") ? nb::borrow<nb::object>(object.attr("_filtration_grid"))
                                                           : nb::none();
          },
          [](Slicer& self, nb::object grid) {
            if (!grid.is_none()) {
              nb::ndarray<nb::ro> array;
              if (nb::try_cast(grid, array, false) && array.ndim() != 2) throw nb::type_error("Expected a 2D grid.");
              if (!nb::isinstance<nb::iterable>(grid))
                throw nb::type_error("Expected a grid as an iterable of iterables.");
              bool nonempty = false;
              for (auto row : nb::borrow<nb::iterable>(grid)) {
                nb::object previous;
                if (!nb::isinstance<nb::iterable>(row)) throw nb::type_error("Expected iterable grid rows.");
                for (auto element : nb::borrow<nb::iterable>(row)) {
                  auto value = nb::hasattr(element, "item") ? element.attr("item")() : nb::borrow<nb::object>(element);
                  if (!nb::isinstance<nb::int_>(value) && !nb::isinstance<nb::float_>(value))
                    throw nb::type_error("Expected arithmetic elements in the grid.");
                  if (previous.is_valid()) {
                    const int less = PyObject_RichCompareBool(value.ptr(), previous.ptr(), Py_LT);
                    if (less < 0) throw nb::python_error();
                    if (less) throw nb::type_error("Expected rows of the grid to be ordered by increasing value.");
                  }
                  previous = std::move(value);
                  nonempty = true;
                }
              }
              if (!nonempty && nb::len(grid) == 0) grid = nb::none();
            }
            nb::find(&self).attr("_filtration_grid") = grid;
          },
          nb::for_setter(nb::arg("grid").none()))
      .def_prop_ro("_projection_grid", [](const Slicer& self) { return projection_grid(self); })
      .def_prop_rw(
          "_generator_basis",
          [](const Slicer& self) -> nb::object {
            auto object = nb::find(&self);
            return nb::hasattr(object, "_basis_data") ? nb::borrow<nb::object>(object.attr("_basis_data")) : nb::none();
          },
          [](Slicer& self, nb::object value) {
            if (!value.is_none() && nb::isinstance<nb::dict>(value)) {
              auto dictionary = nb::cast<nb::dict>(value);
              for (auto item : dictionary) require_cpu(item.second);
              value = dictionary.empty() ? nb::none() : nb::cast(detail::Generator_basis_data(dictionary));
            } else if (!value.is_none()) {
              (void)nb::cast<const detail::Generator_basis_data&>(value);
            }
            nb::find(&self).attr("_basis_data") = value;
          },
          nb::for_setter(nb::arg("value").none()))
      .def_prop_ro("_inf_value",
                   [](const Slicer& self) {
                     return dispatch_grade_scalar(self.grade_view().scalar, [&]<typename T>() -> nb::object {
                       if constexpr (std::is_floating_point_v<T>)
                         return nb::float_(std::numeric_limits<T>::infinity());
                       else
                         return nb::int_(std::numeric_limits<T>::max());
                     });
                   })
      .def_prop_ro("_minus_inf_value",
                   [](const Slicer& self) {
                     return dispatch_grade_scalar(self.grade_view().scalar, [&]<typename T>() -> nb::object {
                       if constexpr (std::is_floating_point_v<T>)
                         return nb::float_(-std::numeric_limits<T>::infinity());
                       else
                         return nb::int_(std::numeric_limits<T>::lowest());
                     });
                   })
      .def_prop_rw(
          "minpres_degree",
          [](const Slicer& self) {
            auto object = nb::find(&self);
            return nb::cast<bool>(object.attr("_is_minpres")) ? nb::cast<int>(object.attr("_pres_degree")) : -1;
          },
          [](Slicer& self, int degree) {
            mark_presentation(self, degree, true, nb::cast<bool>(nb::find(&self).attr("_is_minres")));
          })
      .def_prop_ro("pres_degree",
                   [](const Slicer& self) { return nb::cast<int>(nb::find(&self).attr("_pres_degree")); })
      .def_prop_ro("is_pres",
                   [](const Slicer& self) { return nb::cast<int>(nb::find(&self).attr("_pres_degree")) >= 0; })
      .def_prop_ro("is_minpres", [](const Slicer& self) { return nb::cast<bool>(nb::find(&self).attr("_is_minpres")); })
      .def_prop_rw(
          "is_minres",
          [](const Slicer& self) { return nb::cast<bool>(nb::find(&self).attr("_is_minres")); },
          [](Slicer& self, bool value) {
            auto object = nb::find(&self);
            if (value && !nb::cast<bool>(object.attr("_is_minpres")))
              throw std::invalid_argument("Cannot mark is_minres without minpres_degree.");
            object.attr("_is_minres") = value;
          })
      .def(
          "_mark_minpres",
          [](Slicer& self, int degree, bool resolution) { mark_presentation(self, degree, true, resolution); },
          "degree"_a,
          "is_minres"_a = false)
      .def(
          "_mark_pres", [](Slicer& self, int degree) { mark_presentation(self, degree, false); }, "degree"_a)
      .def("get_dimensions",
           [](const Slicer& self) {
             const auto dimensions = self.get_dimensions();
             return readonly_array(dimensions.data(), {dimensions.size()}, self.get_filtered_complex());
           })
      .def(
          "get_boundaries",
          [](const Slicer& self, bool packed) -> nb::object {
            const auto& complex = self.get_filtered_complex();
            auto topology = self.topology_view();
            if (packed)
              return nb::make_tuple(
                  readonly_array(topology.boundary_offsets.data(), {topology.boundary_offsets.size()}, complex),
                  readonly_array(topology.boundary_cell_ids.data(), {topology.boundary_cell_ids.size()}, complex));
            return multipers::nanobind_utils::tuple_from_size(topology.size(), [&](std::size_t i) {
              auto row = topology.boundary(i);
              return readonly_array(row.data(), {row.size()}, complex);
            });
          },
          "packed"_a = false)
      .def(
          "get_filtration",
          [](const Slicer& self, std::int64_t idx, bool view, bool) { return cell_filtration(self, idx, view); },
          "idx"_a,
          "copy_only_when_necessary"_a = true,
          "raw"_a = false)
      .def(
          "_get_filtrations_impl",
          [](const Slicer& self, bool packed, bool view, bool) { return all_filtrations(self, packed, view); },
          "packed"_a = false,
          "view"_a = false,
          "raw"_a = false)
      .def("get_filtrations_values",
           [](const Slicer& self) -> nb::object { return all_filtrations(self, true, false)[1]; })
      .def("copy",
           [](const Slicer& self) {
             auto out = publish(Slicer(self), &self);
             copy_slice_scalar(nb::find(&self), out);
             return out;
           })
      .def(
          "prune_above_dimension",
          [](Slicer& self, int degree) -> Slicer& {
            require_no_basis(self, "prune_above_dimension");
            self.prune_above_dimension(degree);
            set_slice_scalar(self, std::nullopt);
            return self;
          },
          nb::rv_policy::reference_internal)
      .def(
          "coarsen_on_grid_inplace",
          [](Slicer& self, const Grid_input& grid, bool coordinate) -> Slicer& {
            self.coarsen_on_grid(grid_views(grid), coordinate);
            set_slice_scalar(self, std::nullopt);
            return self;
          },
          "grid"_a.noconvert(),
          "coordinates"_a,
          nb::rv_policy::reference_internal)
      .def(
          "coarsen_on_grid_copy",
          [](const Slicer& self, const Grid_input& grid) {
            Slicer result(self);
            result.coarsen_on_grid(grid_views(grid), true);
            return publish(std::move(result), &self);
          },
          "grid"_a.noconvert())
      .def(
          "_restrict_to_grid",
          [](const Slicer& self, const Grid_input& grid, const Grid_input& retained_grid) {
            const auto target = grid_views(grid);
            const auto retained = grid_views(retained_grid);
            Slicer result(self);
            {
              nb::gil_scoped_release release;
              result.replace_complex(restrict_complex_to_grid(self.get_filtered_complex(), target, retained));
            }
            return publish(std::move(result), &self);
          },
          "grid"_a.noconvert(),
          "retained_grid"_a.noconvert())
      .def(
          "_grid_squeeze_exact_raw",
          [](Slicer& self, bool inplace) {
            auto squeezed = self.get_filtered_complex().coarsen_exact();
            if (squeezed.second.empty()) throw nb::value_error("empty filtration grid");
            // The sorted distinct axes go straight to the grid's backing attribute as a list of owned arrays; the
            // setter's checks hold by construction.
            nb::list grid;
            for (auto& axis : squeezed.second)
              grid.append(std::visit(
                  [](auto& values) {
                    using T = typename std::remove_cvref_t<decltype(values)>::value_type;
                    const auto size = values.size();
                    return nb::cast(multipers::nanobind_utils::owned_array<T>(std::move(values), {size}));
                  },
                  axis));
            nb::object out;
            if (inplace) {
              self.replace_complex(std::move(squeezed.first));
              set_slice_scalar(self, std::nullopt);
              out = nb::find(&self);
            } else {
              Slicer result(self);
              result.replace_complex(std::move(squeezed.first));
              out = publish(std::move(result), &self);
            }
            out.attr("_filtration_grid") = grid;
            return out;
          },
          "inplace"_a)
      .def(
          "to_colexical",
          [](const Slicer& self, bool permutation) -> nb::object {
            require_no_basis(self, "to_colexical");
            auto result = build_permuted_slicer(self);
            auto object = publish(std::move(result.first), &self);
            if (permutation) {
              const auto count = result.second.size();
              return nb::make_tuple(object,
                                    multipers::nanobind_utils::owned_array<Cell_id>(std::move(result.second), {count}));
            }
            return object;
          },
          "return_permutation"_a = false)
      .def("permute_generators",
           [](const Slicer& self, const std::vector<Cell_id>& order) {
             require_no_basis(self, "permute_generators");
             return publish(build_permuted_slicer(self, order), &self);
           })
      .def(
          "_push_to_line_impl",
          [](Slicer& self,
             nb::handle base,
             nb::object direction,
             const std::optional<Grid_input>& axes,
             const std::string& scalar) -> Slicer& {
            // Parse first: an invalid name must leave the current slice untouched.
            const auto parsed_scalar = slice_scalar_named(scalar);
            const auto points = vector_from_python<double>(base);
            const auto vectors = direction.is_none() ? std::vector<double>{} : vector_from_python<double>(direction);
            if (axes) {
              // The Python wrapper promotes the axes to their common scalar.
              const auto views = grid_views(*axes);
              project_to_line(self.get_filtered_complex(), views, points, vectors, self.get_slice());
            } else {
              self.push_to(points, vectors);
            }
            // Both projections compute geometric times in double, whatever the grade or axis scalar. Barcodes read
            // them in `scalar`: the name of the line's real result dtype.
            set_slice_scalar(self, parsed_scalar);
            return self;
          },
          "basepoint"_a,
          "direction"_a.none(),
          "axes"_a.noconvert().none(),
          "scalar"_a,
          nb::rv_policy::reference_internal)
      .def("_initialize_persistence_computation",
           &persistence_on_slice<&Slicer::initialize_persistence_computation>,
           "ignore"_a,
           "values"_a.noconvert().none(),
           nb::rv_policy::reference_internal)
      .def("_update_persistence_computation",
           &persistence_on_slice<&Slicer::update_persistence_computation>,
           "ignore"_a,
           "values"_a.noconvert().none(),
           nb::rv_policy::reference_internal)
      .def(
          "_get_barcode_raw",
          [](Slicer& self, const std::optional<std::string>& grid_scalar) -> nb::tuple {
            // The slice's recorded scalar; for a reset slice, that of its grid or storage: `grid_scalar` names the
            // common NumPy dtype of the squeezed Slicer's projection-grid axes, None for mixed axes or no grid.
            auto scalar = slice_scalar(self);
            if (!scalar) scalar = grid_scalar ? slice_scalar_named(*grid_scalar) : line_slice_scalar(self);
            return dispatch_slice_scalar(*scalar, [&]<typename T>() {
              return barcode_to_python<T>(self.get_flat_barcode<true, T>());
            });
          },
          "grid_scalar"_a.none() = nb::none())
      .def("get_barcode_idx",
           [](Slicer& self) {
             const auto barcode = self.get_flat_barcode<true, std::int64_t, true>();
             return multipers::nanobind_utils::tuple_from_size(barcode.size(), [&](std::size_t degree) -> nb::object {
               std::vector<std::int64_t> flat;
               for (const auto& bar : barcode[degree]) {
                 flat.push_back(bar[0]);
                 flat.push_back(bar[1]);
               }
               return nb::cast(
                   multipers::nanobind_utils::owned_array<std::int64_t>(std::move(flat), {barcode[degree].size(), 2}));
             });
           })
      .def(
          "_compute_persistence_on_slices",
          [](Slicer& self, const Grade_input<2>& slices, bool ignore) -> nb::tuple {
            return std::visit(
                [&](const auto& array) -> nb::tuple {
                  const auto batch = array.view();
                  if (batch.shape(1) != self.get_number_of_cycle_generators())
                    throw std::invalid_argument("Each scalar filtration must have one value per generator.");
                  const auto scalar = explicit_barcode_scalar(self, array);
                  // Every worker has the source cell count validated above. Decode into its existing slice.
                  auto decode = [&](auto& worker, std::size_t row) {
                    decode_scalar_slice(worker.get_slice(), batch, row);
                    // Only serial and vineyard batches write the Slicer's own worker.
                    if constexpr (std::is_same_v<std::remove_cvref_t<decltype(worker)>, Slicer>)
                      if (row == 0) set_slice_scalar(self, scalar);
                  };
                  return dispatch_slice_scalar(scalar, [&]<typename T>() {
                    auto barcodes = detail::_persistence_on_slices<false, T>(self, decode, batch.shape(0), ignore);
                    return multipers::nanobind_utils::tuple_from_size(
                        barcodes.size(),
                        [&](std::size_t i) -> nb::object { return barcode_to_python<T>(barcodes[i]); });
                  });
                },
                slices);
          },
          "values"_a.noconvert(),
          "ignore_infinite_filtration_values"_a = true)
      .def(
          "_make_filtration_non_decreasing_raw",
          [](Slicer& self) -> Slicer& {
            self.make_filtration_non_decreasing();
            set_slice_scalar(self, std::nullopt);
            return self;
          },
          nb::rv_policy::reference_internal)
      .def(
          "_simplify_filtration_raw",
          [](Slicer& self) -> Slicer& {
            const auto& complex = self.get_filtered_complex();
            const auto topology = complex.topology_view();
            auto replacement = dispatch_grade_scalar(complex.grade_view(), [&]<typename T>() {
              using Fil = multipers::tmp_interface::Multi_critical_filtration<T>;
              auto values = physical_filtration_values<Fil>(complex);
              for (auto& value : values) value.simplify();
              auto out = complex_from_filtration_values(topology, values);
              return convert_complex(out, instance_config(self));
            });
            self.replace_complex(std::move(replacement));
            set_slice_scalar(self, std::nullopt);
            return self;
          },
          nb::rv_policy::reference_internal)
      .def(
          "_normalize_filtrations_raw",
          [](Slicer& self, nb::object box) -> Slicer& {
            if (box.is_none())
              self.normalize_filtration_values();
            else {
              auto rows = matrix_from_python<double>(box);
              if (rows.size() != 2) throw nb::value_error("Normalization box must have two rows.");
              self.normalize_filtration_values(Box<double>(rows[0], rows[1]));
            }
            set_slice_scalar(self, std::nullopt);
            return self;
          },
          "box"_a = nb::none(),
          nb::rv_policy::reference_internal)
      .def(
          "_clean_filtration_grid_raw",
          [](Slicer& self) -> Slicer& {
            auto object = nb::find(&self);
            auto grid = nb::borrow<nb::object>(object.attr("filtration_grid"));
            if (grid.is_none()) throw std::runtime_error("No grid to clean.");
            auto used = detail::Compacted_squeezed_filtration_grid::collect_used_squeezed_coordinates(self);
            detail::Compacted_squeezed_filtration_grid compact(grid, used);
            std::vector<Numeric_axis_view> coordinates;
            coordinates.reserve(compact.coordinates.size());
            for (const auto& axis : compact.coordinates)
              coordinates.push_back({Grade_scalar::Int64, axis.data(), axis.size()});
            self.coarsen_on_grid(coordinates, true);
            set_slice_scalar(self, std::nullopt);
            object.attr("filtration_grid") = compact.filtrationGrid;
            return self;
          },
          nb::rv_policy::reference_internal)
      .def(
          "compute_kernel_projective_cover",
          [](const Slicer& self, std::optional<int> degree) {
            require_no_basis(self, "compute_kernel_projective_cover");
            return publish(build_slicer_from_projective_cover_kernel(self, degree.value_or(self.get_max_dimension())),
                           &self);
          },
          "dim"_a = nb::none())
      .def("_info_string",
           [](const Slicer& self) {
             std::ostringstream stream;
             stream << self;
             return stream.str();
           })
      .def(
          "_to_scc_raw",
          [](const Slicer& self,
             const std::string& path,
             int degree,
             bool rivet,
             bool ignore,
             bool strip,
             bool reverse) { write_slicer_to_scc_file(path, self, degree, rivet, ignore, strip, reverse); },
          "path"_a,
          "degree"_a = -1,
          "rivet_compatible"_a = false,
          "ignore_last_generators"_a = false,
          "strip_comments"_a = false,
          "reverse"_a = false)
      .def("__getstate__",
           [](const Slicer& self) {
             nb::dict metadata;
             auto object = nb::find(&self);
             for (const char* name : {"filtration_grid",
                                      "_filtration_container",
                                      "_pres_degree",
                                      "_is_minpres",
                                      "_is_minres",
                                      "_generator_basis"})
               metadata[name] = object.attr(name);
             // The serialized state holds the slice: keep the scalar it is read in.
             metadata["_slice_scalar"] = nb::getattr(object, "_slice_scalar", nb::none());
             const auto bytes = get_serialization_size_of(self);
             auto buffer = std::make_unique<char[]>(bytes);
             if (serialize_value_to_char_buffer(self, buffer.get()) != buffer.get() + bytes)
               throw std::runtime_error("Invalid slicer serialization.");
             const auto config = instance_config(self);
             auto stored_config = config_dict(config);
             stored_config["_matrix_form"] = config.backend->matrix_form;
             return nb::make_tuple(1, stored_config, metadata, wrap_native_state_bytes(std::move(buffer), bytes));
           })
      .def("__setstate__", [](Slicer* self, nb::tuple state) {
        if (state.size() != 4 || nb::cast<int>(state[0]) != 1)
          throw std::runtime_error("Invalid serialized slicer state.");
        auto stored_config = nb::cast<nb::dict>(state[1]);
        auto config = config_from_kwargs(stored_config);
        if (!stored_config.contains("_matrix_form")) throw std::runtime_error("Invalid serialized slicer options.");
        // The stored form must be the selected row's: a pickle cannot select an algorithm the row does not name.
        if (nb::cast<int>(stored_config["_matrix_form"]) != config.backend->matrix_form)
          throw std::runtime_error("Invalid serialized slicer matrix form.");
        nb::ndarray<const char, nb::ndim<1>, nb::numpy, nb::c_contig, nb::device::cpu> bytes;
        if (!nb::try_cast(state[3], bytes, false)) throw std::runtime_error("Invalid serialized slicer state.");
        Slicer parsed({}, config.factory());
        const auto* end = deserialize_value_from_char_buffer(parsed, std::span<const char>(bytes.data(), bytes.size()));
        if (end != bytes.data() + bytes.size()) throw std::runtime_error("Invalid serialized slicer state.");
        const auto grades = parsed.grade_view();
        if (grades.scalar != config.scalar || parsed.get_filtered_complex().is_kcritical() != config.kcritical ||
            (grades.storage != Lifetime_storage::OneCritical && grades.storage != Lifetime_storage::MultiCritical))
          throw std::runtime_error("Serialized slicer configuration disagrees with its chain.");
        auto metadata = nb::cast<nb::dict>(state[2]);
        for (auto item : metadata) {
          const auto name = nb::cast<std::string>(item.first);
          if (name != "filtration_grid" && name != "_filtration_container" && name != "_pres_degree" &&
              name != "_is_minpres" && name != "_is_minres" && name != "_generator_basis" && name != "_slice_scalar")
            throw std::runtime_error("Invalid serialized slicer metadata.");
          if (name == "_slice_scalar") (void)parse_slice_scalar(item.second);
          if (name == "_filtration_container" && nb::cast<std::string>(item.second) != config.container)
            throw std::runtime_error("Serialized slicer container metadata disagrees with its configuration.");
        }
        new (self) Slicer(std::move(parsed));
        auto object = nb::find(self);
        nb::inst_mark_ready(object);
        initialize_metadata(object, config);
        // States from before the slice provenance read their slice as a reset one.
        set_slice_scalar(*self, std::nullopt);
        for (auto item : metadata) object.attr(nb::cast<std::string>(item.first).c_str()) = item.second;
      });
  multipers::slicer_bindings::bind_query_extras(cls);
}
}  // namespace mpnb

// Free invariant methods (#69): GUDHI's generic Euler/Hilbert/rank algorithms on the runtime Slicer. The slicer is
// only read; every sweep runs on private workers. Returned atoms are int32 coordinates and weights; the row count
// comes from the weights, so empty measures keep their width: (0, 1 + p) Hilbert, (0, 1 + 2p) rank.
namespace multipers::slicer_bindings {

template <typename I>
inline const Gudhi::multi_persistence::Slicer& invariant_slicer(nb::handle slicer,
                                                                const std::vector<I>& grid_shape,
                                                                bool zero_pad,
                                                                const char* what) {
  if (!nb::isinstance<Gudhi::multi_persistence::Slicer>(slicer)) throw std::runtime_error("Unsupported slicer type.");
  const auto& native = nb::cast<const Gudhi::multi_persistence::Slicer&>(slicer);
  if (grid_shape.size() != native.get_number_of_parameters()) [[unlikely]]
    throw std::runtime_error(std::string("Internal error: invalid ") + what + " grid shape.");
  for (const auto extent : grid_shape)
    if (extent < I{zero_pad ? 1 : 0}) [[unlikely]]
      throw std::runtime_error(std::string("Internal error: invalid ") + what + " grid shape.");
  return native;
}

template <typename T, typename I>
inline nb::tuple signed_measure_to_python(Gudhi::multi_persistence::Signed_measure<I, T>&& sm, std::size_t width) {
  const std::size_t rows = sm.values.size();
  if (sm.coordinates.size() != rows * width) throw std::logic_error("Internal error: inconsistent signed measure.");
  return nb::make_tuple(nb::cast(multipers::nanobind_utils::owned_array<I>(std::move(sm.coordinates), {rows, width})),
                        nb::cast(multipers::nanobind_utils::owned_array<T>(std::move(sm.values), {rows})));
}

template <typename T, typename I>
inline nb::tuple compute_hilbert_signed_measure(nb::handle slicer,
                                                const std::vector<I>& grid_shape,
                                                const std::vector<I>& degrees,
                                                bool zero_pad,
                                                int n_jobs,
                                                bool verbose,
                                                bool ignore_inf) {
  const auto& native = invariant_slicer(slicer, grid_shape, zero_pad, "Hilbert");
  if (native.get_number_of_parameters() < 2)
    throw std::logic_error("Not implemented for " + std::to_string(native.get_number_of_parameters()) +
                           " < 2 parameters.");
  Gudhi::multi_persistence::Signed_measure<I, T> sm;
  {
    nb::gil_scoped_release release;
    sm = Gudhi::multi_persistence::compute_hilbert_signed_measure<T, I>(
        native, grid_shape, degrees, zero_pad, ignore_inf, verbose, n_jobs);
  }
  return signed_measure_to_python<T, I>(std::move(sm), 1 + grid_shape.size());
}

template <typename T, typename I>
inline nb::tuple compute_hilbert_signed_measure_sparse(nb::handle slicer,
                                                       const std::vector<I>& grid_shape,
                                                       const std::vector<I>& degrees,
                                                       bool zero_pad,
                                                       int n_jobs,
                                                       bool ignore_inf,
                                                       bool verbose) {
  const auto& native = invariant_slicer(slicer, grid_shape, zero_pad, "sparse Hilbert");
  Gudhi::multi_persistence::Signed_measure<I, T> sm;
  {
    nb::gil_scoped_release release;
    sm = Gudhi::multi_persistence::compute_sparse_hilbert_signed_measure<T, I>(
        native, grid_shape, degrees, zero_pad, ignore_inf, verbose, n_jobs);
  }
  return signed_measure_to_python<T, I>(std::move(sm), 1 + grid_shape.size());
}

template <typename T, typename I>
inline nb::tuple compute_rank_tensor(nb::handle slicer,
                                     const std::vector<I>& grid_shape,
                                     const std::vector<I>& degrees,
                                     int n_jobs,
                                     bool ignore_inf) {
  const auto& native = invariant_slicer(slicer, grid_shape, false, "rank tensor");
  std::pair<std::vector<T>, std::vector<I>> tensor;
  {
    nb::gil_scoped_release release;
    tensor = Gudhi::multi_persistence::compute_rank_invariant<T, I>(native, grid_shape, degrees, ignore_inf, n_jobs);
  }
  // [degree slot, birth axes..., death axes...]; repeated degrees keep separate slots.
  const std::size_t total = tensor.first.size();
  return nb::make_tuple(nb::cast(multipers::nanobind_utils::owned_array<T>(std::move(tensor.first), {total})),
                        nb::cast(tensor.second));
}

template <typename T, typename I>
inline nb::tuple compute_rank_signed_measure_sparse(nb::handle slicer,
                                                    const std::vector<I>& grid_shape,
                                                    const std::vector<I>& degrees,
                                                    bool zero_pad,
                                                    int n_jobs,
                                                    bool ignore_inf) {
  const auto& native = invariant_slicer(slicer, grid_shape, zero_pad, "sparse rank");
  Gudhi::multi_persistence::Signed_measure<I, T> sm;
  {
    nb::gil_scoped_release release;
    sm = Gudhi::multi_persistence::compute_sparse_rank_signed_measure<T, I>(
        native, grid_shape, degrees, zero_pad, ignore_inf, n_jobs);
  }
  return signed_measure_to_python<T, I>(std::move(sm), 1 + 2 * grid_shape.size());
}

inline Gudhi::multi_persistence::Module_interface<double> compute_module_approximation_from_slicer(
    nb::handle slicer,
    const std::vector<double>& direction,
    double max_error,
    Gudhi::multi_persistence::Box<double> box,
    bool threshold,
    bool complete,
    bool verbose,
    int n_jobs) {
  auto& native = nb::cast<Gudhi::multi_persistence::Slicer&>(slicer);
  const auto grades = native.grade_view();
  if (grades.scalar != Gudhi::multi_persistence::Grade_scalar::Float64 ||
      grades.encoding != Gudhi::multi_persistence::Grade_encoding::Physical) {
    throw std::runtime_error("Module approximation requires physical float64 grades.");
  }
  // Matrix, Clement and Graph rows provide vineyards; GudhiCohomology does not.
  if (!native.is_vineyard()) {
    throw std::runtime_error("Module approximation requires a Matrix or Graph vineyard backend.");
  }
  Gudhi::multi_persistence::Module<double> mod;
  {
    nb::gil_scoped_release release;
    mod = Gudhi::multi_persistence::multiparameter_module_approximation(native,
                                                                        max_error,
                                                                        box.get_lower_corner(),
                                                                        box.get_upper_corner(),
                                                                        direction,
                                                                        threshold,
                                                                        complete,
                                                                        verbose,
                                                                        n_jobs);
  }
  return {std::move(mod), std::move(box)};
}

}  // namespace multipers::slicer_bindings

#endif
