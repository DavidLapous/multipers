#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

#include <stdexcept>
#include <string>
#include <utility>

#include "nanobind_registry_runtime.hpp"
#include "interface_helper_structs.h"

namespace multipers::nanobind_helpers {

template <typename ComplexFactory, typename ResultFactory>
nanobind::object build_minpres_slicer_output_for_target(nanobind::object target,
                                                        const Gudhi::multi_persistence::Slicer& input,
                                                        int degree,
                                                        bool keep_generators,
                                                        const char* backend_name,
                                                        ComplexFactory&& compute_complex,
                                                        ResultFactory&& compute_with_generators) {
  if (!keep_generators) {
    auto complex = [&] {
      nanobind::gil_scoped_release release;
      return std::forward<ComplexFactory>(compute_complex)();
    }();
    auto output = build_slicer_object_from_complex(target, std::move(complex));
    output.attr("_generator_basis") = nanobind::none();
    return output;
  }
  auto result = [&] {
    nanobind::gil_scoped_release release;
    auto result = std::forward<ResultFactory>(compute_with_generators)();
    if (result.second.row_indices.size() != result.second.row_grades.size())
      throw std::runtime_error(std::string(backend_name) + " generator-basis extraction failed: row count mismatch.");
    return result;
  }();
  Gudhi::multi_persistence::detail::Generator_basis_data basis(input.get_filtered_complex(), degree, result.second);
  auto output = build_slicer_object_from_complex(target, std::move(result.first));
  output.attr("_generator_basis") = nanobind::cast(std::move(basis));
  return output;
}

}  // namespace multipers::nanobind_helpers
