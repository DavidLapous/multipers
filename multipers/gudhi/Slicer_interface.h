#ifndef MP_PY_SLICER_H_INCLUDED
#define MP_PY_SLICER_H_INCLUDED

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <gudhi/Slicer.h>
#include <gudhi/slicer_helpers.h>
#include "interface_helper_structs.h"
#include "Persistence_provider_interface.h"
#include "nanobind_array_utils.hpp"
#include "nanobind_object_utils.hpp"

namespace multipers::slicer_bindings {
namespace nb = nanobind;
using namespace Gudhi::multi_persistence;
using Complex = Multi_parameter_filtered_complex;

struct Runtime_config {
  Grade_scalar scalar = Grade_scalar::Float64;
  bool kcritical = false;
  std::string container = "Contiguous";
  Backend_options options;

  Backend_factory factory() const { return multipers::persistence_provider::backend_factory(options); }
};

inline const char* scalar_name(Grade_scalar scalar) {
  switch (scalar) {
    case Grade_scalar::Int32:
      return "int32";
    case Grade_scalar::Int64:
      return "int64";
    case Grade_scalar::Float32:
      return "float32";
    case Grade_scalar::Float64:
      return "float64";
  }
  throw std::invalid_argument("Unsupported grade scalar.");
}

inline std::string backend_name(const Backend_options& options) {
  return multipers::persistence_provider::provider_name(options);
}

inline const char* column_name(Column_policy column) {
  switch (column) {
    case Column_policy::UnorderedSet:
      return "UNORDERED_SET";
    case Column_policy::Vector:
      return "VECTOR";
    case Column_policy::IntrusiveSet:
      return "INTRUSIVE_SET";
  }
  throw std::invalid_argument("Unsupported column policy.");
}

inline Runtime_config parse_config(bool vine,
                                   bool kcritical,
                                   nb::handle dtype,
                                   std::string column,
                                   std::string backend,
                                   std::string container) {
  Runtime_config result;
  const auto name = multipers::nanobind_utils::numpy_dtype_name(dtype);
  if (name == "int32")
    result.scalar = Grade_scalar::Int32;
  else if (name == "int64")
    result.scalar = Grade_scalar::Int64;
  else if (name == "float32")
    result.scalar = Grade_scalar::Float32;
  else if (name != "float64")
    throw nb::value_error("Unimplemented slicer dtype.");
  using multipers::nanobind_utils::lowercase_copy;
  column = lowercase_copy(column);
  container = lowercase_copy(container);
  Column_policy column_policy = Column_policy::UnorderedSet;
  if (column == "unordered_set")
    column_policy = Column_policy::UnorderedSet;
  else if (column == "vector")
    column_policy = Column_policy::Vector;
  else if (column == "intrusive_set")
    column_policy = Column_policy::IntrusiveSet;
  else
    throw nb::value_error("Unimplemented slicer column policy.");
  // Provider name, matrix form and vineyard policy are shared with experimental sessions.
  result.options = multipers::persistence_provider::resolve_backend(backend, vine);
  result.options.column = column_policy;
  if (container == "contiguous" || container == "flat" || container == "flat_container")
    result.container = "Contiguous";
  else if (container == "multi_critical" || container == "dynamic" || container == "nested_container")
    result.container = "Multi_critical";
  else
    throw nb::value_error("Unimplemented slicer filtration container.");
  if (result.options.kind != Backend_kind::Matrix && result.options.column != Column_policy::UnorderedSet)
    throw nb::value_error("Graph and GudhiCohomology require UNORDERED_SET columns.");
  if (result.options.kind == Backend_kind::Graph &&
      (result.scalar == Grade_scalar::Int64 || result.scalar == Grade_scalar::Float32))
    throw nb::value_error("Unimplemented graph slicer grade configuration.");
  result.kcritical = kcritical;
  return result;
}

inline nb::dict config_dict(const Runtime_config& config) {
  nb::dict result;
  result["dtype"] = scalar_name(config.scalar);
  result["is_vineyard"] = config.options.vineyard;
  result["is_k_critical"] = config.kcritical;
  result["col"] = column_name(config.options.column);
  result["pers_backend"] = backend_name(config.options);
  result["filtration_container"] = config.container;
  return result;
}

inline Runtime_config instance_config(const Slicer& slicer) {
  Runtime_config result;
  result.scalar = slicer.grade_view().scalar;
  result.kcritical = slicer.get_filtered_complex().is_kcritical();
  result.options = slicer.backend_options();
  auto self = nb::find(&slicer);
  if (self.is_valid() && nb::hasattr(self, "_filtration_container"))
    result.container = nb::cast<std::string>(self.attr("_filtration_container"));
  return result;
}

inline nb::capsule snapshot_capsule(const Complex& complex) {
  return nb::capsule(new Complex(complex), [](void* value) noexcept { delete static_cast<Complex*>(value); });
}

template <typename T>
inline nb::object readonly_array(const T* data, const std::vector<std::size_t>& shape, const Complex& complex) {
  auto owner = snapshot_capsule(complex);
  nb::ndarray<nb::numpy, const T> result(data, shape.size(), shape.data(), owner);
  return nb::cast(result);
}

inline void require_cpu(nb::handle input) {
  nb::ndarray<nb::ro> array;
  if (nb::try_cast(input, array, false)) {
    detail::_require_cpu_array(array);
    return;
  }
  if (nb::isinstance<nb::iterable>(input) && !nb::isinstance<nb::str>(input))
    for (nb::handle child : nb::borrow<nb::iterable>(input)) {
      nb::ndarray<nb::ro> nested;
      if (nb::try_cast(child, nested, false)) detail::_require_cpu_array(nested);
    }
}

template <typename T, typename U>
inline T checked_input_value(U value) {
  if constexpr (std::is_integral_v<T>) {
    bool fits;
    if constexpr (std::is_integral_v<U>) {
      fits = std::in_range<T>(value);
    } else {
      // Use an exclusive power-of-two upper bound: INT64_MAX rounds up in double.
      const auto bound = std::ldexp(U(1), std::numeric_limits<T>::digits);
      fits = std::isfinite(value) && std::trunc(value) == value && value >= (std::is_signed_v<T> ? -bound : U(0)) &&
             value < bound;
    }
    if (!fits) throw nb::value_error("Input value is not representable in the destination integer type.");
  } else if constexpr (std::is_integral_v<U>) {
    using Unsigned = std::make_unsigned_t<U>;
    const auto magnitude = value < 0 ? Unsigned(0) - static_cast<Unsigned>(value) : static_cast<Unsigned>(value);
    const auto bits = std::bit_width(magnitude);
    constexpr auto precision = std::numeric_limits<T>::digits;
    if (bits > precision && (magnitude & ((Unsigned(1) << (bits - precision)) - 1)) != 0)
      throw nb::value_error("Integer input is not exactly representable in the destination grade type.");
  } else {
    if (std::isfinite(value) && std::abs(value) > std::numeric_limits<T>::max())
      throw nb::value_error("Input value is not representable in the destination grade type.");
  }
  return static_cast<T>(value);
}

template <typename T>
inline T checked_python_value(nb::handle input) {
  if (PyIndex_Check(input.ptr())) {
    auto integer = nb::steal<nb::object>(PyNumber_Index(input.ptr()));
    if (!integer.is_valid()) throw nb::python_error();
    if constexpr (std::is_unsigned_v<T>) {
      const auto value = PyLong_AsUnsignedLongLong(integer.ptr());
      if (!PyErr_Occurred()) return checked_input_value<T>(value);
    } else {
      int overflow = 0;
      const auto value = PyLong_AsLongLongAndOverflow(integer.ptr(), &overflow);
      if (!overflow && !PyErr_Occurred()) return checked_input_value<T>(value);
      if constexpr (std::is_floating_point_v<T>) {
        if (overflow > 0 && !PyErr_Occurred()) {
          const auto unsigned_value = PyLong_AsUnsignedLongLong(integer.ptr());
          if (!PyErr_Occurred()) return checked_input_value<T>(unsigned_value);
        }
      }
    }
    PyErr_Clear();
    throw nb::value_error("Input value is not representable in the destination numeric type.");
  }
  double value;
  if (!nb::try_cast(input, value)) throw nb::type_error("Expected an integer or real numeric input.");
  return checked_input_value<T>(value);
}

template <std::size_t Rank, typename Function>
inline bool map_original_array(nb::handle input, Function&& function) {
  nb::ndarray<nb::ro> original;
  if (!nb::try_cast(input, original, false)) {
    if (nb::hasattr(input, "dtype") || nb::hasattr(input, "__dlpack__"))
      throw nb::type_error("Unsupported numeric array dtype, layout or device.");
    return false;
  }
  detail::_require_cpu_array(original);
  if (original.ndim() != Rank) throw nb::value_error("Numeric array has an invalid number of dimensions.");
  return detail::_dispatch_dtype(
      input,
      [&]<typename U>() {
        nb::ndarray<const U, nb::ndim<Rank>> array;
        if (!nb::try_cast(input, array, false)) throw nb::type_error("Unsupported numeric array layout.");
        function(array.view());
        return true;
      },
      []() -> bool { throw nb::type_error("Unsupported numeric array dtype."); },
      []() -> bool { throw nb::type_error("Unsupported numeric array dtype."); });
}

template <typename T>
inline std::vector<T> vector_from_python(nb::handle input) {
  require_cpu(input);
  std::vector<T> values;
  if (map_original_array<1>(input, [&](const auto& view) {
        values.resize(view.shape(0));
        for (std::size_t i = 0; i < values.size(); ++i) values[i] = checked_input_value<T>(view(i));
      }))
    return values;
  if (!nb::isinstance<nb::iterable>(input) || nb::isinstance<nb::str>(input))
    throw nb::type_error("Numeric inputs must be arrays or numeric iterables.");
  for (auto value : nb::borrow<nb::iterable>(input)) values.push_back(checked_python_value<T>(value));
  return values;
}

template <typename T>
inline std::vector<T> strict_packed_vector(nb::handle input) {
  nb::ndarray<const T, nb::ndim<1>, nb::any_contig> array;
  if (!nb::try_cast(input, array, false))
    throw nb::type_error(
        "Packed topology requires contiguous arrays with exact int64 offsets and int32 indices/dimensions.");
  detail::_require_cpu_array(array);
  const auto view = array.view();
  std::vector<T> values(array.size());
  for (std::size_t i = 0; i < values.size(); ++i) values[i] = view(i);
  return values;
}

template <typename Function>
inline decltype(auto) dispatch_grade_scalar(Grade_scalar scalar, Function&& function) {
  switch (scalar) {
    case Grade_scalar::Int32:
      return function.template operator()<std::int32_t>();
    case Grade_scalar::Int64:
      return function.template operator()<std::int64_t>();
    case Grade_scalar::Float32:
      return function.template operator()<float>();
    case Grade_scalar::Float64:
      return function.template operator()<double>();
  }
  throw std::invalid_argument("Unsupported grade scalar.");
}

template <typename Function>
inline decltype(auto) dispatch_grade_scalar(Grade_view view, Function&& function) {
  return dispatch_grade_scalar(view.encoding == Grade_encoding::Indexed ? Grade_scalar::Int32 : view.scalar,
                               std::forward<Function>(function));
}

inline std::optional<detail::Generator_basis_data> generator_basis(const Slicer& slicer) {
  auto object = nb::find(&slicer);
  if (!object.is_valid() || !nb::hasattr(object, "_generator_basis")) return std::nullopt;
  auto value = object.attr("_generator_basis");
  if (value.is_none()) return std::nullopt;
  if (nb::isinstance<nb::dict>(value)) return detail::Generator_basis_data(nb::cast<nb::dict>(value));
  return nb::cast<detail::Generator_basis_data>(value);
}

inline void require_no_basis(const Slicer& slicer, const char* operation) {
  const auto object = nb::find(&slicer);
  if (object.is_valid() && nb::hasattr(object, "_generator_basis") && !object.attr("_generator_basis").is_none())
    throw std::invalid_argument(
        std::string(operation) +
        " does not transport `_generator_basis`; discard the basis explicitly before this transformation.");
}

inline void initialize_metadata(nb::handle object, const Runtime_config& config) {
  object.attr("filtration_grid") = nb::none();
  object.attr("_filtration_container") = config.container;
  object.attr("_pres_degree") = -1;
  object.attr("_is_minpres") = false;
  object.attr("_is_minres") = false;
  object.attr("_generator_basis") = nb::none();
}

inline void copy_metadata(nb::handle source, nb::handle target) {
  // A Slicer's backing grid was validated on assignment: share it. Other sources go through the checked setter.
  if (nb::hasattr(source, "_filtration_grid"))
    target.attr("_filtration_grid") = source.attr("_filtration_grid");
  else if (nb::hasattr(source, "filtration_grid"))
    target.attr("filtration_grid") = source.attr("filtration_grid");
  for (const char* name : {"_filtration_container", "_pres_degree", "_is_minpres", "_is_minres", "_generator_basis"})
    if (nb::hasattr(source, name)) target.attr(name) = source.attr(name);
}

inline nb::object publish(Slicer result, const Slicer* source = nullptr) {
  auto object = nb::cast(std::move(result));
  initialize_metadata(object, instance_config(nb::cast<const Slicer&>(object)));
  if (source) copy_metadata(nb::find(source), object);
  return object;
}

inline nb::object cell_filtration(const Slicer& slicer, std::int64_t cell, bool view) {
  const auto& complex = slicer.get_filtered_complex();
  if (cell < 0) cell += complex.num_cells();
  if (cell < 0 || static_cast<std::size_t>(cell) >= complex.num_cells())
    throw std::out_of_range("Generator index out of range.");
  auto grades = complex.grade_view();
  const auto [begin, end] = complex.corner_range(static_cast<Cell_id>(cell));
  return dispatch_grade_scalar(grades, [&]<typename T>() -> nb::object {
    auto values = static_cast<const T*>(grades.values);
    const auto width = grades.num_parameters;
    const auto count = (end - begin) * width;
    std::vector<std::size_t> shape = grades.storage == Lifetime_storage::OneCritical
                                         ? std::vector<std::size_t>{count}
                                         : std::vector<std::size_t>{static_cast<std::size_t>(end - begin), width};
    const T* start = count ? values + begin * width : values;
    if (view) return readonly_array(start, shape, complex);
    std::vector<T> copy;
    if (count) copy.assign(start, start + count);
    return nb::cast(multipers::nanobind_utils::owned_array<T>(std::move(copy), shape));
  });
}

inline nb::object all_filtrations(const Slicer& slicer, bool packed, bool view) {
  const auto& complex = slicer.get_filtered_complex();
  if (!packed && complex.storage_kind() != Lifetime_storage::OneCritical) {
    return multipers::nanobind_utils::tuple_from_size(complex.num_cells(),
                                                      [&](std::size_t i) { return cell_filtration(slicer, i, view); });
  }
  auto grades = complex.grade_view();
  auto values = dispatch_grade_scalar(grades, [&]<typename T>() -> nb::object {
    const auto* data = static_cast<const T*>(grades.values);
    std::vector<std::size_t> shape{
        grades.num_parameters ? grades.value_count / grades.num_parameters : complex.num_cells(),
        grades.num_parameters};
    if (view) return readonly_array(data, shape, complex);
    std::vector<T> copy;
    if (grades.value_count) copy.assign(data, data + grades.value_count);
    return nb::cast(multipers::nanobind_utils::owned_array<T>(std::move(copy), shape));
  });
  if (!packed) return values;
  std::vector<std::int64_t> offsets(complex.num_cells() + 1);
  for (std::size_t i = 0; i < complex.num_cells(); ++i) offsets[i + 1] = complex.corner_range(i).second;
  const auto count = offsets.size();
  return nb::make_tuple(multipers::nanobind_utils::owned_array<std::int64_t>(std::move(offsets), {count}), values);
}
}  // namespace multipers::slicer_bindings
#endif
