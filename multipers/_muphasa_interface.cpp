#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "ext_interface/muphasa_interface.hpp"

#if !MULTIPERS_DISABLE_MUPHASA_INTERFACE
#include "ext_interface/nanobind_registry_runtime.hpp"
#endif

namespace nb = nanobind;
using namespace nb::literals;

#if !MULTIPERS_DISABLE_MUPHASA_INTERFACE
namespace mpmi {

inline multipers::packed_morphism_columns packed_columns(
    nb::ndarray<nb::numpy, const std::uint64_t, nb::ndim<1>, nb::c_contig> indptr,
    nb::ndarray<nb::numpy, const std::uint32_t, nb::ndim<1>, nb::c_contig> indices) {
  return {indptr.data(), indices.data(), indptr.shape(0), indices.shape(0)};
}

void require_grid_squeezed_integer_slicer(const nb::object& slicer) {
  const auto& native = *multipers::nanobind_helpers::cast_slicer(slicer);
  if (!multipers::nanobind_helpers::has_nonempty_filtration_grid(slicer.attr("filtration_grid"))) {
    throw std::invalid_argument("Muphasa backend expects a grid-squeezed slicer.");
  }
  const auto scalar = native.grade_view().scalar;
  if (scalar != Gudhi::multi_persistence::Grade_scalar::Int32 &&
      scalar != Gudhi::multi_persistence::Grade_scalar::Int64) {
    throw std::invalid_argument("Muphasa backend expects a grid-squeezed integer-coordinate slicer.");
  }
}

nb::object minimal_presentation_for_target(nb::object target, int degree, bool full_resolution, bool verbose) {
  const auto& input = *multipers::nanobind_helpers::cast_slicer(target);
  std::optional<Gudhi::multi_persistence::Multi_parameter_filtered_complex> complex;
  std::string error;
  {
    nb::gil_scoped_release release;
    try {
      complex = multipers::muphasa_minpres_contiguous_interface(input, degree, full_resolution, verbose);
    } catch (const std::exception& exc) {
      error = exc.what();
    } catch (...) {
      error = "unknown Muphasa backend error";
    }
  }
  if (!error.empty()) {
    throw std::runtime_error(error);
  }
  return multipers::nanobind_helpers::build_slicer_object_from_complex(target, std::move(*complex));
}

nb::object algebra_operation_for_targets(nb::object source,
                                         nb::object target,
                                         const multipers::packed_morphism_columns& columns,
                                         int degree,
                                         const std::string& op) {
  const auto& source_slicer = *multipers::nanobind_helpers::cast_slicer(source);
  const auto& target_slicer = *multipers::nanobind_helpers::cast_slicer(target);
  std::optional<Gudhi::multi_persistence::Multi_parameter_filtered_complex> complex;
  std::string error;
  {
    nb::gil_scoped_release release;
    try {
      auto source_input = multipers::muphasa_detail::convert_contiguous_slicer_to_input<int>(source_slicer);
      auto target_input = multipers::muphasa_detail::convert_contiguous_slicer_to_input<int>(target_slicer);
      if (source_input.num_parameters != target_input.num_parameters) {
        throw std::invalid_argument("Muphasa source/target parameter counts must agree.");
      }
      std::lock_guard<std::mutex> lock(multipers::muphasa_detail::muphasa_interface_mutex());
      auto raw = multipers::muphasa_detail::compute_free_morphism_op(source_input, target_input, columns, degree, op);
      auto converted = multipers::muphasa_detail::convert_raw_to_output<int>(std::move(raw), degree);
      complex = multipers::build_contiguous_i64_slicer_from_output<int>(
          converted.filtration_values, converted.boundaries, converted.dimensions);
    } catch (const std::exception& exc) {
      error = exc.what();
    } catch (...) {
      error = "unknown Muphasa backend error";
    }
  }
  if (!error.empty()) {
    throw std::runtime_error(error);
  }
  return multipers::nanobind_helpers::build_slicer_object_from_complex(op == "kernel" ? source : target,
                                                                       std::move(*complex));
}

}  // namespace mpmi
#endif

NB_MODULE(_muphasa_interface, m) {
  auto available = []() { return multipers::muphasa_interface_available(); };
  m.def("_is_available", available);
  m.def("available", available);
  m.def("require", [available]() {
    if (!available()) {
      throw std::runtime_error(
          "Muphasa interface is not available in this build. Rebuild multipers with Muphasa support to enable this "
          "backend.");
    }
  });

  m.def(
      "algebra_operation",
      [](const std::string& op,
         nb::object source,
         nb::object target,
         nb::ndarray<nb::numpy, const std::uint64_t, nb::ndim<1>, nb::c_contig> column_indptr,
         nb::ndarray<nb::numpy, const std::uint32_t, nb::ndim<1>, nb::c_contig> row_indices,
         int degree) {
#if MULTIPERS_DISABLE_MUPHASA_INTERFACE
        throw std::runtime_error("Muphasa interface is disabled at compile time.");
#else
        if (op != "kernel" && op != "image") {
          throw std::invalid_argument("Muphasa kernel/image are supported but quotient/coimage are not yet bound.");
        }
        if (!multipers::muphasa_interface_available()) {
          throw std::runtime_error("Muphasa interface is not available.");
        }
        mpmi::require_grid_squeezed_integer_slicer(source);
        mpmi::require_grid_squeezed_integer_slicer(target);
        auto columns = mpmi::packed_columns(column_indptr, row_indices);
        return mpmi::algebra_operation_for_targets(source, target, columns, degree, op);
#endif
      },
      "op"_a,
      "source"_a,
      "target"_a,
      "column_indptr"_a,
      "row_indices"_a,
      "degree"_a);

  m.def(
      "minimal_presentation",
      [](nb::object slicer, int degree, bool full_resolution, bool keep_generators, bool verbose) {
#if MULTIPERS_DISABLE_MUPHASA_INTERFACE
        throw std::runtime_error("Muphasa interface is disabled at compile time.");
#else
        if (keep_generators) {
          throw std::invalid_argument("Muphasa backend does not support keep_generators yet.");
        }
        if (!multipers::muphasa_interface_available()) {
          throw std::runtime_error("Muphasa interface is not available.");
        }
        mpmi::require_grid_squeezed_integer_slicer(slicer);
        return mpmi::minimal_presentation_for_target(slicer, degree, full_resolution, verbose);
#endif
      },
      "slicer"_a,
      "degree"_a,
      "full_resolution"_a = false,
      "keep_generators"_a = false,
      "verbose"_a = false);
}
