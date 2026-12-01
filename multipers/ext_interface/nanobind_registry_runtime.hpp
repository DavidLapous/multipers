#pragma once

#include <nanobind/nanobind.h>
#include <gudhi/Slicer.h>

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "contiguous_slicer_bridge.hpp"
#include "nanobind_registry_helpers.hpp"
#include "nanobind_minpres_degree_block.hpp"

namespace multipers::nanobind_helpers {

BifiltrationMinpresDegreeBlock extract_bifiltration_minpres_degree_block(nanobind::handle source, int degree);
BifiltrationMinpresDegreeBlock extract_bifiltration_minpres_degree_block(const Gudhi::multi_persistence::Slicer& source,
                                                                         int degree);

void copy_slicer_python_state(nanobind::handle source, nanobind::handle target);
Gudhi::multi_persistence::Multi_parameter_filtered_complex convert_slicer_complex(
    const Gudhi::multi_persistence::Multi_parameter_filtered_complex& source,
    Gudhi::multi_persistence::Grade_scalar scalar,
    bool kcritical);
nanobind::object build_slicer_object_from_complex(nanobind::handle original,
                                                  Gudhi::multi_persistence::Multi_parameter_filtered_complex complex,
                                                  std::optional<bool> kcritical = std::nullopt);
nanobind::object convert_slicer(nanobind::handle source, Gudhi::multi_persistence::Grade_scalar scalar, bool kcritical);

}  // namespace multipers::nanobind_helpers
