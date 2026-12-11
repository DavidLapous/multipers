#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>
#include "ext_interface/backend_log_policy.hpp"
#include "graph_mph0/nanobind_interface.hpp"
#include "nanobind_dense_array_utils.hpp"
#include "nanobind_object_utils.hpp"
#include "_slicer_nanobind.h"

namespace nb = nanobind;
namespace runtime = multipers::slicer_bindings;
using namespace nb::literals;
using namespace Gudhi::multi_persistence;
using Complex = Gudhi::multi_persistence::Multi_parameter_filtered_complex;

namespace {
template <typename T, int N>
using Packed_array = nb::ndarray<const T, nb::ndim<N>, nb::c_contig, nb::device::cpu>;

void validate_offsets(std::span<const std::int64_t> offsets, std::size_t cells, std::size_t entries, const char* name) {
  if (cells == std::numeric_limits<std::size_t>::max() || offsets.size() != cells + 1 || offsets.front() != 0)
    throw std::invalid_argument(std::string(name) + " must have one zero-based delimiter per cell plus one.");
  for (std::size_t i = 0; i < offsets.size(); ++i)
    if (offsets[i] < 0 || static_cast<std::uint64_t>(offsets[i]) > entries || (i && offsets[i] < offsets[i - 1]))
      throw std::invalid_argument(std::string(name) + " must be nonnegative, nondecreasing and in range.");
  if (static_cast<std::uint64_t>(offsets.back()) != entries)
    throw std::invalid_argument(std::string(name) + " must span all entries.");
}

// One-critical input has one grade row per cell, a count the core checks; multicritical `corners` delimit each
// cell's rows.
template <bool kcritical>
Complex packed_complex(std::span<const std::int64_t> offsets,
                       std::span<const std::int32_t> faces,
                       std::span<const std::int32_t> dimensions,
                       std::span<const std::int64_t> corners,
                       std::span<const double> values,
                       std::size_t rows,
                       std::size_t width) {
  validate_offsets(offsets, dimensions.size(), faces.size(), "boundary_indptr");
  if constexpr (kcritical) {
    validate_offsets(corners, dimensions.size(), rows, "grade_indptr");
    if ((width == 0 ? rows != 0 : rows > std::numeric_limits<std::size_t>::max() / width) ||
        values.size() != rows * width)
      throw std::invalid_argument("Invalid packed grade shape.");
  }
  if (dimensions.size() > std::numeric_limits<Cell_id>::max())
    throw std::overflow_error("Packed input exceeds the generator index capacity.");
  for (double value : values)
    if (std::isnan(value)) throw std::invalid_argument("Packed grades must not contain NaN.");
  Packed_topology topology;
  topology.dimensions.assign(dimensions.begin(), dimensions.end());
  topology.boundary_offsets.assign(offsets.begin(), offsets.end());
  topology.boundary_indices.reserve(faces.size());
  for (std::size_t i = 0; i < dimensions.size(); ++i) {
    if (dimensions[i] < 0 || (!dimensions[i] && offsets[i] != offsets[i + 1]))
      throw std::invalid_argument("Packed dimensions must be nonnegative and vertices must have empty boundaries.");
    for (auto j = offsets[i]; j < offsets[i + 1]; ++j) {
      const auto face = faces[j];
      if (face < 0 || static_cast<std::size_t>(face) >= i ||
          static_cast<std::int64_t>(dimensions[face]) + 1 != dimensions[i])
        throw std::invalid_argument("Packed boundaries must reference earlier generators of one lower dimension.");
      topology.boundary_indices.push_back(face);
    }
  }
  Packed_grades grades;
  grades.scalar = Grade_scalar::Float64;
  grades.storage = kcritical ? Lifetime_storage::MultiCritical : Lifetime_storage::OneCritical;
  grades.is_kcritical = kcritical;
  grades.cell_count = kcritical ? dimensions.size() : rows;
  grades.num_parameters = dimensions.empty() ? 0 : width;
  grades.cell_corner_offsets.assign(corners.begin(), corners.end());
  grades.physical_values = std::vector<double>(values.begin(), values.end());
  return Complex::from_owned(std::move(topology), std::move(grades));
}

template <bool kcritical>
nb::object build_packed(Packed_array<std::int64_t, 1> offsets,
                        Packed_array<std::int32_t, 1> faces,
                        Packed_array<std::int32_t, 1> dimensions,
                        std::span<const std::int64_t> corners,
                        Packed_array<double, 2> values) {
  auto complex = packed_complex<kcritical>({offsets.data(), offsets.size()},
                                           {faces.data(), faces.size()},
                                           {dimensions.data(), dimensions.size()},
                                           corners,
                                           {values.data(), values.size()},
                                           values.shape(0),
                                           values.shape(1));
  // The default backend row of the core, like every runtime-configured Slicer.
  return runtime::publish(Slicer(std::move(complex), multipers::persistence_provider::default_backend().factory));
}

// Indexed one-critical grades in the core's own index types, copied once into the owned packed complex. The Slicer
// lives in grade-code space: its grid is the read-only identity int32 grid of the checked axis lengths, set on the
// grid's backing attribute as in _grid_squeeze_exact_raw, since the setter's checks hold by construction.
nb::object build_indexed(Packed_array<Chain_offset, 1> offsets,
                         Packed_array<Cell_id, 1> faces,
                         Packed_array<Chain_dimension, 1> dimensions,
                         Packed_array<Grade_index, 2> codes,
                         Packed_array<Chain_offset, 1> axes) {
  if (codes.shape(1) != axes.size()) throw std::invalid_argument("grade_indices must have one column per axis.");
  auto complex =
      Complex::from_owned(std::vector<Chain_offset>(offsets.data(), offsets.data() + offsets.size()),
                          std::vector<Cell_id>(faces.data(), faces.data() + faces.size()),
                          std::vector<Chain_dimension>(dimensions.data(), dimensions.data() + dimensions.size()),
                          std::vector<Grade_index>(codes.data(), codes.data() + codes.size()),
                          std::vector<Chain_offset>(axes.data(), axes.data() + axes.size()));
  auto grid = multipers::nanobind_utils::tuple_from_size(axes.size(), [&](std::size_t p) {
    const std::size_t length = axes.data()[p];
    auto* axis = new std::vector<std::int32_t>(length);
    std::iota(axis->begin(), axis->end(), 0);
    nb::capsule owner(axis, &multipers::nanobind_utils::delete_vector_capsule<std::int32_t>);
    return nb::cast(nb::ndarray<nb::numpy, const std::int32_t, nb::ndim<1>>(axis->data(), {length}, owner));
  });
  auto out = runtime::publish(Slicer(std::move(complex), multipers::persistence_provider::default_backend().factory));
  out.attr("_filtration_grid") = grid;
  return out;
}
}  // namespace

NB_MODULE(_slicer_nanobind, m) {
  m.doc() = "Runtime-configured owning native Slicer bindings";
  m.def("_get_backend_log_mask", [] { return multipers::backend_log_policy::get_backend_log_mask(); });
  m.def(
      "_set_backend_log_mask",
      [](std::uint32_t mask) { multipers::backend_log_policy::set_backend_log_mask(mask); },
      "mask"_a);
  mpnb::bind_generator_basis(m);
  mpnb::bind_slicer(m);
  m.def(
      "_slicer_config",
      [](bool vine,
         bool critical,
         nb::handle dtype,
         std::optional<std::string> column,
         std::string backend,
         std::string container) {
        return runtime::config_dict(
            runtime::parse_config(vine, critical, dtype, std::move(column), std::move(backend), std::move(container)));
      },
      "is_vineyard"_a,
      "is_k_critical"_a,
      "dtype"_a.none(),
      "col"_a.none(),
      "pers_backend"_a,
      "filtration_container"_a);
  m.def(
      "_slicer_descriptor",
      [](const Slicer& slicer) { return runtime::config_dict(runtime::instance_config(slicer)); },
      "slicer"_a);
  // The distinct selectable columns and provider names of the core's backend rows, in display order.
  using Row = multipers::persistence_provider::Backend;
  const auto distinct = [](auto field) {
    std::vector<std::string_view> values;
    for (const auto& row : multipers::persistence_provider::backends()) {
      const std::optional<std::string_view> value = field(row);
      if (value && std::find(values.begin(), values.end(), *value) == values.end()) values.push_back(*value);
    }
    nb::list result;
    for (const auto value : values) result.append(runtime::text(value));
    return nb::tuple(result);
  };
  m.attr("available_columns") = distinct([](const Row& row) { return row.column; });
  nb::list dtypes;
  for (const auto& row : multipers::stored_grades::dtypes) dtypes.append(runtime::text(row.name));
  m.attr("available_dtype") = nb::tuple(dtypes);
  m.attr("available_pers_backend") = distinct([](const Row& row) { return std::optional(row.name); });
  m.attr("available_filtration_container") = nb::make_tuple("Contiguous", "Multi_critical");
  // Four buffers publish a one-critical Slicer, five a multicritical one, even when every lifetime is one corner.
  m.def(
      "_from_packed",
      [](Packed_array<std::int64_t, 1> offsets,
         Packed_array<std::int32_t, 1> faces,
         Packed_array<std::int32_t, 1> dimensions,
         Packed_array<double, 2> values) { return build_packed<false>(offsets, faces, dimensions, {}, values); },
      "boundary_indptr"_a.noconvert(),
      "boundary_flat"_a.noconvert(),
      "generator_dimensions"_a.noconvert(),
      "grades_flat"_a.noconvert());
  m.def(
      "_from_packed",
      [](Packed_array<std::int64_t, 1> offsets,
         Packed_array<std::int32_t, 1> faces,
         Packed_array<std::int32_t, 1> dimensions,
         Packed_array<std::int64_t, 1> corners,
         Packed_array<double, 2> values) {
        return build_packed<true>(offsets, faces, dimensions, {corners.data(), corners.size()}, values);
      },
      "boundary_indptr"_a.noconvert(),
      "boundary_flat"_a.noconvert(),
      "generator_dimensions"_a.noconvert(),
      "grade_indptr"_a.noconvert(),
      "grades_flat"_a.noconvert());
  // Five buffers with unsigned uint64/uint32 CSR, int32 codes and uint64 axis lengths publish an indexed one-critical
  // Slicer on the identity grid of those axes.
  m.def("_from_squeezed_packed",
        &build_indexed,
        "boundary_indptr"_a.noconvert(),
        "boundary_flat"_a.noconvert(),
        "generator_dimensions"_a.noconvert(),
        "grade_indices"_a.noconvert(),
        "axis_lengths"_a.noconvert());
  m.def("_graph_mph0_minimal_presentation",
        &mpnb::graph_mph0_minimal_presentation,
        "slicer"_a,
        "degree"_a,
        "full_resolution"_a,
        "finite_grid_masks"_a = nb::none());

  m.def(
      "_compute_hilbert_signed_measure",
      [](nb::handle slicer,
         nb::handle shape_input,
         nb::handle degrees_input,
         bool zero_pad,
         std::int32_t n_jobs,
         bool verbose,
         bool ignore) {
        auto shape = multipers::nanobind_utils::cast_vector<std::int32_t>(shape_input);
        auto degrees = multipers::nanobind_utils::cast_vector<std::int32_t>(degrees_input);
        return runtime::compute_hilbert_signed_measure<std::int32_t, std::int32_t>(
            slicer, shape, degrees, zero_pad, n_jobs, verbose, ignore);
      },
      "slicer"_a,
      "grid_shape"_a,
      "degrees"_a,
      "zero_pad"_a = false,
      "n_jobs"_a = 0,
      "verbose"_a = false,
      "ignore_inf"_a = true);
  m.def(
      "_compute_hilbert_signed_measure_sparse",
      [](nb::handle slicer,
         nb::handle shape_input,
         nb::handle degrees_input,
         bool zero_pad,
         std::int32_t n_jobs,
         bool ignore,
         bool verbose) {
        auto shape = multipers::nanobind_utils::cast_vector<std::int32_t>(shape_input);
        auto degrees = multipers::nanobind_utils::cast_vector<std::int32_t>(degrees_input);
        return runtime::compute_hilbert_signed_measure_sparse<std::int32_t, std::int32_t>(
            slicer, shape, degrees, zero_pad, n_jobs, ignore, verbose);
      },
      "slicer"_a,
      "grid_shape"_a,
      "degrees"_a,
      "zero_pad"_a = false,
      "n_jobs"_a = 0,
      "ignore_inf"_a = true,
      "verbose"_a = false);
  m.def(
      "_compute_rank_tensor",
      [](nb::handle slicer, nb::handle shape_input, nb::handle degrees_input, std::int32_t n_jobs, bool ignore) {
        auto shape = multipers::nanobind_utils::cast_vector<std::int32_t>(shape_input);
        auto degrees = multipers::nanobind_utils::cast_vector<std::int32_t>(degrees_input);
        return runtime::compute_rank_tensor<std::int32_t, std::int32_t>(slicer, shape, degrees, n_jobs, ignore);
      },
      "slicer"_a,
      "grid_shape"_a,
      "degrees"_a,
      "n_jobs"_a = 0,
      "ignore_inf"_a = true);
  m.def(
      "_compute_rank_signed_measure_sparse",
      [](nb::handle slicer,
         nb::handle shape_input,
         nb::handle degrees_input,
         bool zero_pad,
         std::int32_t n_jobs,
         bool ignore) {
        auto shape = multipers::nanobind_utils::cast_vector<std::int32_t>(shape_input);
        auto degrees = multipers::nanobind_utils::cast_vector<std::int32_t>(degrees_input);
        return runtime::compute_rank_signed_measure_sparse<std::int32_t, std::int32_t>(
            slicer, shape, degrees, zero_pad, n_jobs, ignore);
      },
      "slicer"_a,
      "grid_shape"_a,
      "degrees"_a,
      "zero_pad"_a = false,
      "n_jobs"_a = 0,
      "ignore_inf"_a = true);
  m.def(
      "_compute_module_approximation_from_slicer",
      [](nb::handle slicer,
         nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> direction,
         double error,
         nb::ndarray<nb::numpy, const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> box,
         bool threshold,
         bool complete,
         bool verbose,
         int jobs) {
        if (box.shape(0) != 2 || (direction.size() && box.shape(1) != direction.size()))
          throw nb::value_error("box must have shape (2, num_parameters).");
        auto directions = runtime::vector_from_python<double>(nb::cast(direction));
        auto bounds = mpnb::matrix_from_python<double>(nb::cast(box));
        return runtime::compute_module_approximation_from_slicer(
            slicer, directions, error, Box<double>(bounds[0], bounds[1]), threshold, complete, verbose, jobs);
      },
      "slicer"_a,
      "direction"_a,
      "max_error"_a,
      "box"_a,
      "threshold"_a = false,
      "complete"_a = true,
      "verbose"_a = false,
      "n_jobs"_a = -1);
}
