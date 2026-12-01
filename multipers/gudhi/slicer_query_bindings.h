#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <gudhi/multi_persistence_landscapes.h>
#include <python_interfaces/construction_utils.h>
#include <python_interfaces/numpy_utils.h>
#include "Slicer_interface.h"

namespace multipers::slicer_bindings {
namespace query_detail {
namespace nb = nanobind;
using Slicer = Gudhi::multi_persistence::Slicer;
using Index = Slicer::Index;
using Dimension = Slicer::Dimension;
using Basis = Gudhi::multi_persistence::detail::Generator_basis_data;
using Selected_cycle = std::pair<Dimension, std::vector<Index>>;
template <typename T, std::size_t N>
using Array = nb::ndarray<const T, nb::ndim<N>>;

// Returned arrays own their exact immutable payload, independently of subsequent queries.
template <typename T>
inline nb::object owned_array(std::vector<T> values, std::vector<std::size_t> shape) {
  auto* owner = new std::vector<T>(std::move(values));
  nb::capsule capsule(owner, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  return nb::cast(nb::ndarray<nb::numpy, const T>(owner->data(), shape.size(), shape.data(), capsule));
}

inline std::vector<std::pair<Dimension, std::uint64_t>> public_order(Slicer& slicer) {
  if (!slicer.persistence_computation_is_initialized())
    throw std::logic_error("Representative cycles require initialized persistence.");
  const auto pairs = slicer.default_worker().pairs();
  std::vector<std::pair<Dimension, std::uint64_t>> out;
  out.reserve(pairs.bar_ids.size());
  for (std::size_t slot = 0; slot < pairs.bar_ids.size(); ++slot)
    out.emplace_back(pairs.homological_degrees[slot], pairs.bar_ids[slot]);
  std::stable_sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  return out;
}

inline std::size_t normalize_index(std::int64_t index, std::size_t size) {
  if (size > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
    throw std::overflow_error("Barcode is too large for Python indexing.");
  const auto count = static_cast<std::int64_t>(size);
  if (index < -count || index >= count) throw std::out_of_range("Barcode index is out of range.");
  return static_cast<std::size_t>(index < 0 ? index + count : index);
}

inline std::vector<Selected_cycle> selected_cycles(Slicer& slicer,
                                                   const std::vector<std::pair<Dimension, std::uint64_t>>& order,
                                                   const std::vector<std::int64_t>& indices,
                                                   bool update) {
  // Validate the whole selection before refreshing any cache.
  for (auto index : indices) normalize_index(index, order.size());
  std::unordered_set<std::uint64_t> refreshed;
  if (update && indices.size() > 1) refreshed.reserve(indices.size());
  std::vector<Selected_cycle> out;
  out.reserve(indices.size());
  for (auto index : indices) {
    const auto [dimension, bar_id] = order[normalize_index(index, order.size())];
    const bool refresh = update && (indices.size() == 1 || refreshed.insert(bar_id).second);
    auto cycle = slicer.default_worker().representative_cycle(bar_id, refresh);
    std::sort(cycle.begin(), cycle.end());
    out.emplace_back(dimension, std::move(cycle));
  }
  return out;
}

inline nb::tuple boundaries(const Slicer& slicer,
                            Dimension dimension,
                            const std::vector<Index>& cycle,
                            const std::optional<Basis>& basis,
                            bool legacy_zero = false) {
  if (legacy_zero && cycle.empty()) throw std::runtime_error("A cycle should not be empty");
  if (basis && dimension == basis->degree) {
    auto expanded = basis->expand_cycle(cycle);
    return Gudhi::python::_build_tuple(expanded.size(), [&](std::size_t i) {
      const auto size = expanded[i].size();
      return owned_array(std::move(expanded[i]), {size});
    });
  }
  auto owner = snapshot_capsule(slicer.get_filtered_complex());
  if (legacy_zero && slicer.get_boundary(cycle.front()).empty()) {
    const auto boundary = slicer.get_boundary(cycle.front());
    return nb::make_tuple(nb::ndarray<nb::numpy, const Index>(boundary.data(), {boundary.size()}, owner));
  }
  return Gudhi::python::_build_tuple(cycle.size(), [&](std::size_t i) {
    const auto boundary = slicer.get_boundary(cycle[i]);
    return nb::cast(nb::ndarray<nb::numpy, const Index>(boundary.data(), {boundary.size()}, owner));
  });
}

inline nb::object representative_cycle(Slicer& slicer,
                                       std::int64_t index,
                                       bool update,
                                       const std::string& format,
                                       bool expand) {
  if (format != "cell_ids" && format != "boundaries")
    throw std::invalid_argument("Representative cycle format must be 'cell_ids' or 'boundaries'.");
  auto basis = expand ? generator_basis(slicer) : std::optional<Basis>{};
  std::vector<Selected_cycle> cycles;
  {
    nb::gil_scoped_release release;
    cycles = selected_cycles(slicer, public_order(slicer), {index}, update);
    if (format == "cell_ids" && basis && cycles[0].first == basis->degree)
      cycles[0].second = basis->expand_cycle_cell_ids(cycles[0].second);
  }
  auto& [dimension, ids] = cycles[0];
  if (format == "boundaries") return boundaries(slicer, dimension, ids, basis);
  const auto size = ids.size();
  return owned_array(std::move(ids), {size});
}

inline nb::list representative_cycle_ids(Slicer& slicer, nb::handle indices_object, bool update, bool expand) {
  require_cpu(indices_object);
  nb::ndarray<nb::ro> array;
  if (nb::try_cast(indices_object, array, false) && array.ndim() != 1)
    throw std::invalid_argument("barcode_indices has to be one-dimensional.");
  const auto indices = vector_from_python<std::int64_t>(indices_object);
  nb::list out;
  if (indices.empty()) return out;
  const auto basis = expand ? generator_basis(slicer) : std::optional<Basis>{};
  std::vector<Selected_cycle> cycles;
  {
    nb::gil_scoped_release release;
    cycles = selected_cycles(slicer, public_order(slicer), indices, update);
    if (basis)
      for (auto& [dimension, ids] : cycles)
        if (dimension == basis->degree) ids = basis->expand_cycle_cell_ids(ids);
  }
  for (auto& [dimension, ids] : cycles) {
    const auto size = ids.size();
    out.append(owned_array(std::move(ids), {size}));
  }
  return out;
}

inline bool intersects(const Slicer& slicer,
                       const std::vector<Index>& cycle,
                       const std::unordered_set<Index>& points,
                       std::vector<std::int8_t>& cache) {
  const auto topology = slicer.topology_view();
  auto cell_intersects = [&](auto&& self, Index cell) -> bool {
    auto& cached = cache.at(cell);
    if (cached >= 0) return cached != 0;
    bool hit = topology.dimensions[cell] == 0 && points.contains(cell);
    if (topology.dimensions[cell] != 0)
      for (auto face : topology.boundary(cell))
        if (self(self, face)) {
          hit = true;
          break;
        }
    cached = static_cast<std::int8_t>(hit);
    return hit;
  };
  for (auto cell : cycle)
    if (cell_intersects(cell_intersects, cell)) return true;
  return false;
}

inline nb::object representative_cycles(Slicer& slicer,
                                        bool update,
                                        std::optional<Dimension> dimension,
                                        nb::object indices_object,
                                        nb::object points_object) {
  const auto basis = generator_basis(slicer);
  std::unordered_set<Index> points;
  const bool filter = !points_object.is_none();
  if (filter) {
    require_cpu(points_object);
    Array<Index, 1> values;
    if (!nb::try_cast(points_object, values, false))
      throw std::invalid_argument("intersect_points has to be a 1D uint32 numpy array.");
    const auto view = values.view();
    points.reserve(view.shape(0));
    for (std::size_t i = 0; i < view.shape(0); ++i) points.insert(view(i));
    if (basis && (!dimension || *dimension != 1))
      if (PyErr_WarnEx(PyExc_UserWarning,
                       "When there is a generator basis, points to intersect are ignored for dimensions different of 1 "
                       "for now: to be implemented.",
                       1) < 0)
        throw nb::python_error();
  }
  if (!indices_object.is_none()) require_cpu(indices_object);
  std::vector<std::int64_t> indices;
  std::vector<std::pair<Dimension, std::uint64_t>> order;
  {
    nb::gil_scoped_release release;
    order = public_order(slicer);
  }
  const auto max_dimension = slicer.get_max_dimension();
  const std::size_t dimension_count = max_dimension < 0 ? 0 : static_cast<std::size_t>(max_dimension) + 1;
  for (const auto& [dim, id] : order)
    if (dim < 0) throw std::invalid_argument("Dimension-grouped cycles require nonnegative degrees.");
  if (dimension) {
    if (*dimension < 0) throw std::invalid_argument("Dimension has to be nonnegative.");
    std::erase_if(order, [&](const auto& bar) { return bar.first != *dimension; });
    if (!indices_object.is_none()) {
      Array<std::int64_t, 1> values;
      if (!nb::try_cast(indices_object, values, false))
        throw std::invalid_argument(
            "When dimension is specified, barcode_indices has to be either None or a 1D numpy array.");
      const auto view = values.view();
      indices.reserve(view.shape(0));
      for (std::size_t i = 0; i < view.shape(0); ++i) indices.push_back(view(i));
    }
  } else if (!indices_object.is_none()) {
    Array<std::int64_t, 2> values;
    if (!nb::try_cast(indices_object, values, false))
      throw std::invalid_argument(
          "When dimension is not specified, barcode_indices has to be either None or a 2D numpy array.");
    const auto view = values.view();
    if (view.shape(1) != 2) throw std::invalid_argument("`barcode_indices` has to be of shape (*, 2).");
    std::vector<std::size_t> offsets(dimension_count + 1, 0);
    for (const auto& [dim, id] : order) ++offsets[dim + 1];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    indices.reserve(view.shape(0));
    for (std::size_t i = 0; i < view.shape(0); ++i) {
      const auto dim = view(i, 0), index = view(i, 1);
      if (dim < 0 || static_cast<std::size_t>(dim) >= dimension_count)
        throw std::invalid_argument("Given dimension in `idx` is not valid or out of bound.");
      if (index < 0 || static_cast<std::size_t>(index) >= offsets[dim + 1] - offsets[dim])
        throw std::invalid_argument("Given bar index in `idx` is not valid or out of bound.");
      indices.push_back(static_cast<std::int64_t>(offsets[dim]) + index);
    }
  }
  if (indices_object.is_none()) {
    indices.resize(order.size());
    std::iota(indices.begin(), indices.end(), 0);
  }
  std::vector<Selected_cycle> cycles;
  std::vector<bool> included;
  {
    nb::gil_scoped_release release;
    cycles = selected_cycles(slicer, order, indices, update);
    included.resize(cycles.size(), true);
    std::vector<std::int8_t> cache;
    if (filter && !basis) cache.assign(slicer.get_number_of_cycle_generators(), -1);
    for (std::size_t i = 0; i < cycles.size(); ++i) {
      const auto& [dim, ids] = cycles[i];
      if (!filter) continue;
      if (!basis)
        included[i] = intersects(slicer, ids, points, cache);
      else if (dim == 1) {
        included[i] = false;
        const auto expanded = dim == basis->degree ? basis->expand_cycle(ids) : [&] {
          std::vector<std::vector<Index>> result;
          result.reserve(ids.size());
          for (auto id : ids) {
            const auto boundary = slicer.get_boundary(id);
            result.emplace_back(boundary.begin(), boundary.end());
          }
          return result;
        }();
        for (const auto& boundary : expanded)
          for (auto vertex : boundary)
            if (points.contains(vertex)) included[i] = true;
      }
    }
  }
  nb::list selected_dimension;
  auto grouped = Gudhi::python::_build_tuple(dimension ? 0 : dimension_count, [](std::size_t) { return nb::list(); });
  for (std::size_t i = 0; i < cycles.size(); ++i) {
    if (!included[i]) continue;
    const auto& [dim, ids] = cycles[i];
    auto cycle = boundaries(slicer, dim, ids, basis, true);
    if (cycle.size() == 0) continue;
    if (dimension)
      selected_dimension.append(cycle);
    else
      nb::cast<nb::list>(grouped[dim]).append(cycle);
  }
  if (dimension) return selected_dimension;
  return grouped;
}

inline nb::object most_persistent_cycles(Slicer& slicer, int dimension, int count, bool update, bool ids_only) {
  if (dimension < 0 || count < 0) throw std::invalid_argument("Dimension and number of cycles have to be positive.");
  const auto basis = ids_only ? std::optional<Basis>{} : generator_basis(slicer);
  std::vector<std::vector<Index>> cycles;
  {
    nb::gil_scoped_release release;
    cycles = slicer.default_worker().get_n_most_persistent_cycles(dimension, count, update);
  }
  if (cycles.empty()) return nb::make_tuple();
  auto wrap = [&](std::size_t i) -> nb::object {
    if (!ids_only) return boundaries(slicer, dimension, cycles[i], basis, true);
    const auto size = cycles[i].size();
    return owned_array(std::move(cycles[i]), {size});
  };
  if (count == 1) return wrap(0);
  return Gudhi::python::_build_tuple(cycles.size(), wrap);
}

template <typename Scalar>
inline nb::object landscapes_typed(Slicer& slicer,
                                   nb::handle x_object,
                                   nb::handle y_object,
                                   nb::handle direction_object,
                                   std::size_t x_stride,
                                   std::size_t y_stride,
                                   double dt,
                                   int degree,
                                   nb::handle ks_object,
                                   int n_jobs,
                                   bool ignore_infinite) {
  using Grid_array = nb::ndarray<const Scalar, nb::ndim<1>, nb::any_contig>;
  using K_array = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::any_contig>;
  Grid_array x_array, y_array, direction_array;
  K_array ks_array;
  if (!nb::try_cast(x_object, x_array, false) || !nb::try_cast(y_object, y_array, false) ||
      !nb::try_cast(direction_object, direction_array, false))
    throw std::invalid_argument(
        "Landscape axes and direction must be contiguous one-dimensional arrays of the slicer dtype.");
  if (!nb::try_cast(ks_object, ks_array, false))
    throw std::invalid_argument("Landscape ks must be a contiguous one-dimensional int32 array.");
  const auto x = Numpy_span(x_array);
  const auto y = Numpy_span(y_array);
  const auto direction = Numpy_span(direction_array);
  const auto ks = Numpy_span(ks_array);
  if (slicer.get_number_of_parameters() != 2)
    throw nb::value_error("Landscapes can only be computed for bi-filtrations.");
  if (x.size() == 0 || y.size() == 0) throw nb::value_error("Landscape grid axes must be non-empty.");
  if (direction.size() != 2) throw nb::value_error("Landscape direction must be two-dimensional.");
  if (x_stride == 0 || y_stride == 0) throw nb::value_error("Landscape grid strides must be strictly positive.");
  if (!std::isfinite(dt) || dt <= 0.0)
    throw nb::value_error("Landscape grid step must be finite and strictly positive.");
  if (x.size() > std::numeric_limits<std::size_t>::max() / y.size() ||
      (ks.size() != 0 && x.size() * y.size() > std::numeric_limits<std::size_t>::max() / ks.size()))
    throw nb::value_error("Landscape output grid is too large.");
  if (degree < 0) throw nb::value_error("Degree has to be positive.");
  for (auto value : x)
    if (!std::isfinite(value)) throw nb::value_error("Landscape x-grid must be finite.");
  for (auto value : y)
    if (!std::isfinite(value)) throw nb::value_error("Landscape y-grid must be finite.");
  for (auto value : direction) {
    if (!std::isfinite(value)) throw nb::value_error("Landscape direction must be finite.");
    if (value <= 0.0) throw nb::value_error("Landscape direction must be strictly positive.");
  }
  for (auto k : ks)
    if (k < 0) throw nb::value_error("Landscape ks must be strictly positive.");
  std::vector<double> out;
  {
    nb::gil_scoped_release release;
    out = Gudhi::multi_persistence::compute_slicer_landscapes_on_grid(
        slicer, x, y, direction, x_stride, y_stride, dt, degree, ks, ignore_infinite, n_jobs);
  }
  return owned_array(std::move(out), {ks.size(), x.size(), y.size()});
}

inline nb::object landscapes(Slicer& slicer,
                             nb::handle x_object,
                             nb::handle y_object,
                             nb::handle direction_object,
                             std::size_t x_stride,
                             std::size_t y_stride,
                             double dt,
                             int degree,
                             nb::handle ks_object,
                             int n_jobs,
                             bool ignore_infinite) {
  require_cpu(x_object);
  require_cpu(y_object);
  require_cpu(direction_object);
  require_cpu(ks_object);
  return dispatch_grade_scalar(slicer.grade_view().scalar, [&]<typename Scalar>() {
    return landscapes_typed<Scalar>(slicer,
                                    x_object,
                                    y_object,
                                    direction_object,
                                    x_stride,
                                    y_stride,
                                    dt,
                                    degree,
                                    ks_object,
                                    n_jobs,
                                    ignore_infinite);
  });
}
}  // namespace query_detail

inline void bind_query_extras(nanobind::class_<Gudhi::multi_persistence::Slicer>& cls) {
  using namespace nanobind::literals;
  cls.def("get_representative_cycles",
          &query_detail::representative_cycles,
          "update"_a = true,
          "dim"_a = nanobind::none(),
          "idx"_a = nanobind::none(),
          "intersect_points"_a = nanobind::none())
      .def("get_representative_cycle",
           &query_detail::representative_cycle,
           "barcode_index"_a,
           "update"_a = true,
           nanobind::kw_only(),
           "format"_a = "cell_ids",
           "expand_generator_basis"_a = true,
           "Return one dimension-major flattened barcode representative, with Python negative indexing. "
           "Cell IDs are sorted; retained generator bases are expanded over F2 by default.")
      .def("get_representative_cycle_ids",
           &query_detail::representative_cycle_ids,
           "barcode_indices"_a,
           "update"_a = true,
           nanobind::kw_only(),
           "expand_generator_basis"_a = true,
           "Return owned sorted stable cell IDs in requested barcode order, preserving duplicates and negative "
           "indexing. Refresh only requested caches; expand retained generator bases over F2 by default.")
      .def("get_most_persistent_cycles",
           &query_detail::most_persistent_cycles,
           "dim"_a = 1,
           "n"_a = 1,
           "update"_a = true,
           "idx"_a = false)
      .def("_landscapes_on_grid",
           &query_detail::landscapes,
           "xgrid"_a,
           "ygrid"_a,
           "direction"_a,
           "stride_i"_a,
           "stride_j"_a,
           "dt"_a,
           "degree"_a,
           "ks"_a,
           "n_jobs"_a = 0,
           "ignore_infinite_filtration_values"_a = true);
}
}  // namespace multipers::slicer_bindings
