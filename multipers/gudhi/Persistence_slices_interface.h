#pragma once

#include <cstdint>
#include <gudhi/multi_simplex_tree_helpers.h>
#include <gudhi/Multi_filtration/Flat_array_filtration.h>
#include <gudhi/Multi_filtration/Nested_array_filtration.h>
#include <gudhi/Multi_filtration/Degree_bifiltration.h>
#include <gudhi/Multi_parameter_filtration_value.h>

namespace multipers::tmp_interface {
template <typename Filtration>
using SimplexTreeMultiOptions = Gudhi::multi_persistence::Simplex_tree_options_multidimensional_filtration<Filtration>;

enum Filtration_containers_strs : std::uint8_t { Nested_container, Flat_container, Degree_rips };

template <typename T, bool Co = false, bool OneCritical = false>
using Degree_rips_bifiltration = Gudhi::multi_filtration::
    Multi_parameter_filtration_value<Gudhi::multi_filtration::Degree_bifiltration<T>, Co, OneCritical>;
template <typename T, bool Co = false, bool OneCritical = false>
using Dynamic_multi_parameter_filtration = Gudhi::multi_filtration::
    Multi_parameter_filtration_value<Gudhi::multi_filtration::Nested_array_filtration<T>, Co, OneCritical>;
template <typename T, bool Co = false, bool OneCritical = false>
using Multi_parameter_filtration = Gudhi::multi_filtration::
    Multi_parameter_filtration_value<Gudhi::multi_filtration::Flat_array_filtration<T>, Co, OneCritical>;
template <Filtration_containers_strs container, bool is_kcritical, typename T>
using filtration_options = std::conditional_t<container == Nested_container,
                                              Dynamic_multi_parameter_filtration<T, false, !is_kcritical>,
                                              std::conditional_t<container == Flat_container,
                                                                 Multi_parameter_filtration<T, false, !is_kcritical>,
                                                                 Degree_rips_bifiltration<T, false, !is_kcritical>>>;
template <typename T>
using One_critical_filtration = Multi_parameter_filtration<T, false, true>;
template <typename T>
using Multi_critical_filtration = Multi_parameter_filtration<T, false, false>;
}  // namespace multipers::tmp_interface

#if !defined(MULTIPERS_BUILD_CORE_TEMPLATES) && __has_include(<filtrations_extern_templates.h>)
#include <filtrations_extern_templates.h>
#endif
