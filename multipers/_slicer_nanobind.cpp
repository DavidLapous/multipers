#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <cstdint>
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
      [](bool vine, bool critical, nb::handle dtype, std::string column, std::string backend, std::string container) {
        return runtime::config_dict(
            runtime::parse_config(vine, critical, dtype, std::move(column), std::move(backend), std::move(container)));
      },
      "is_vineyard"_a,
      "is_k_critical"_a,
      "dtype"_a,
      "col"_a,
      "pers_backend"_a,
      "filtration_container"_a);
  m.def(
      "_slicer_descriptor",
      [](const Slicer& slicer) { return runtime::config_dict(runtime::instance_config(slicer)); },
      "slicer"_a);
  m.attr("available_columns") = nb::make_tuple("UNORDERED_SET", "VECTOR", "INTRUSIVE_SET");
  m.attr("available_dtype") = nb::make_tuple("int32", "int64", "float32", "float64");
  m.attr("available_pers_backend") = nb::make_tuple("Matrix", "Clement", "Graph", "GudhiCohomology");
  m.attr("available_filtration_container") = nb::make_tuple("Contiguous", "Multi_critical");
  m.def(
      "build_contiguous_f64_slicer_from_packed_f64",
      [](nb::handle offsets, nb::handle ids, nb::handle dimensions, nb::handle grades) {
        const runtime::Runtime_config config;
        return runtime::publish(Slicer(
            mpnb::complex_from_packed(offsets, ids, dimensions, grades, config), config.options, config.factory()));
      },
      "boundary_indptr"_a,
      "boundary_flat"_a,
      "generator_dimensions"_a,
      "grades_flat"_a);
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
