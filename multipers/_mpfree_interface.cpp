#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

#include <stdexcept>

#include "ext_interface/mpfree_interface.hpp"

#if !MULTIPERS_DISABLE_MPFREE_INTERFACE
#include "ext_interface/nanobind_generator_basis.hpp"
#include "ext_interface/nanobind_registry_runtime.hpp"
#endif

namespace nb = nanobind;
using namespace nb::literals;

#if !MULTIPERS_DISABLE_MPFREE_INTERFACE
#include "mpfree/global.h"
#include "ext_interface/slicer_grade_dispatch.hpp"

namespace mpmi {

using Complex = Gudhi::multi_persistence::Multi_parameter_filtered_complex;

// The Slicer adapters of the raw mpfree interface: only this binding reads stored Slicer grades.
multipers::detail::mpfree_raw_result mpfree_raw_from_slicer(const Gudhi::multi_persistence::Slicer& slicer,
                                                            int degree,
                                                            bool use_chunk,
                                                            bool use_clearing,
                                                            bool verbose_output,
                                                            bool capture_generators) {
  const auto dimensions = slicer.get_dimensions();
  const auto encoding = slicer.grade_view().encoding;
  return multipers::dispatch_slicer_grades(slicer, [&]<typename T>(const auto& filtrations) {
    for (std::size_t cell = 0; cell < filtrations.size(); ++cell) {
      const auto filtration = filtrations[cell];
      if (filtration.num_parameters() != 2 || filtration.num_generators() != 1) {
        throw std::invalid_argument("mpfree bridge expects 1-critical slicers with exactly 2 filtration parameters.");
      }
    }
    return multipers::detail::compute_mpfree_minpres_raw(
        dimensions,
        filtrations.size(),
        dimensions.size(),
        [&](std::size_t cell) {
          return std::make_pair(multipers::checked_provider_double(filtrations[cell](0, 0), encoding),
                                multipers::checked_provider_double(filtrations[cell](0, 1), encoding));
        },
        [&](std::size_t cell) { return slicer.get_boundary(cell); },
        degree,
        use_chunk,
        use_clearing,
        verbose_output,
        capture_generators);
  });
}

Complex mpfree_minpres_from_slicer(const Gudhi::multi_persistence::Slicer& input,
                                   int degree,
                                   bool full_resolution,
                                   bool use_chunk,
                                   bool use_clearing,
                                   bool verbose_output) {
  auto raw = mpfree_raw_from_slicer(input, degree, use_chunk, use_clearing, verbose_output, false);
  auto out = multipers::detail::convert_minpres_to_output<int>(raw.min_rep, degree, full_resolution);
  return multipers::build_contiguous_f64_slicer_from_output<int>(out.filtration_values, out.boundaries, out.dimensions);
}

std::pair<Complex, multipers::mpfree_generator_matrix_output<int> > mpfree_minpres_with_generators_from_slicer(
    const Gudhi::multi_persistence::Slicer& input,
    int degree,
    bool full_resolution,
    bool use_chunk,
    bool use_clearing,
    bool verbose_output) {
  auto raw = mpfree_raw_from_slicer(input, degree, use_chunk, use_clearing, verbose_output, true);
  auto out = multipers::detail::convert_minpres_with_generators_to_output<int>(raw, degree, full_resolution);
  return std::make_pair(
      multipers::build_contiguous_f64_slicer_from_output<int>(out.minimal_presentation.filtration_values,
                                                              out.minimal_presentation.boundaries,
                                                              out.minimal_presentation.dimensions),
      std::move(out.generator_matrix));
}

nb::object minimal_presentation_for_target(nb::object target,
                                           int degree,
                                           bool full_resolution,
                                           bool use_clearing,
                                           bool use_chunk,
                                           bool verbose,
                                           bool keep_generators) {
  const auto& input = *multipers::nanobind_helpers::cast_slicer(target);
  return multipers::nanobind_helpers::build_minpres_slicer_output_for_target(
      target,
      input,
      degree,
      keep_generators,
      "mpfree",
      [&] { return mpfree_minpres_from_slicer(input, degree, full_resolution, use_chunk, use_clearing, verbose); },
      [&] {
        return mpfree_minpres_with_generators_from_slicer(
            input, degree, full_resolution, use_chunk, use_clearing, verbose);
      });
}

}  // namespace mpmi
#endif

NB_MODULE(_mpfree_interface, m) {
  auto available = []() { return multipers::mpfree_interface_available(); };
  m.def("_is_available", available);
  m.def("available", available);
  m.def("require", [available]() {
    if (!available()) {
      throw std::runtime_error(
          "mpfree interface is not available in this build. Rebuild multipers with mpfree support to enable this "
          "backend.");
    }
  });
  m.def(
      "minimal_presentation",
      [](nb::object slicer,
         int degree,
         bool full_resolution,
         bool use_clearing,
         bool use_chunk,
         bool keep_generators,
         bool verbose) {
#if MULTIPERS_DISABLE_MPFREE_INTERFACE
        (void)slicer;
        (void)degree;
        (void)full_resolution;
        (void)use_clearing;
        (void)use_chunk;
        (void)keep_generators;
        (void)verbose;
        throw std::runtime_error("mpfree interface is disabled at compile time.");
#else
        if (!multipers::mpfree_interface_available()) {
          throw std::runtime_error("mpfree interface is not available.");
        }
        return mpmi::minimal_presentation_for_target(
            slicer, degree, full_resolution, use_clearing, use_chunk, verbose, keep_generators);
#endif
      },
      "slicer"_a,
      "degree"_a,
      "full_resolution"_a = true,
      "use_clearing"_a = true,
      "use_chunk"_a = true,
      "keep_generators"_a = false,
      "verbose"_a = false);
}
