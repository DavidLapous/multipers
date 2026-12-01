#pragma once

#include <nanobind/nanobind.h>
#include <gudhi/Slicer.h>
#include "../gudhi/Multi_simplex_tree_interface.h"

#include <optional>
#include <string_view>
#include <utility>

#include "nanobind_wrapper_types.hpp"
#include "nanobind_object_utils.hpp"

namespace nb = nanobind;

namespace multipers::nanobind_helpers {

template <typename... Types>
struct type_list {};

#include <_simplextree_nanobind_registry.inc>

using multipers::nanobind_utils::has_template_id;
using multipers::nanobind_utils::maybe_template_id_of;
using multipers::nanobind_utils::template_id_of;

// The simplex tree interface is the nanobind class itself (no Python-state wrapper since #68).
template <typename Desc>
using simplextree_wrapper_t = typename Desc::interface_type;

struct Slicer_descriptor {
  Gudhi::multi_persistence::Grade_scalar scalar;
  Gudhi::multi_persistence::Grade_encoding encoding;
  bool is_kcritical;
  bool is_vine;
  std::string_view dtype_name;
  std::string_view column_type;
  std::string_view backend_type;
  std::string_view filtration_container;
};

inline bool is_slicer_instance(nb::handle input) { return nb::isinstance<Gudhi::multi_persistence::Slicer>(input); }

inline bool is_slicer_object(nb::handle input) { return is_slicer_instance(input); }

inline Gudhi::multi_persistence::Slicer* cast_slicer(nb::handle input) {
  if (!is_slicer_instance(input)) throw nb::type_error("Expected a native Slicer instance.");
  return nb::cast<Gudhi::multi_persistence::Slicer*>(input);
}

inline Slicer_descriptor slicer_descriptor(nb::handle input) {
  using namespace Gudhi::multi_persistence;
  const auto& slicer = *cast_slicer(input);
  const auto grades = slicer.grade_view();
  const auto& options = slicer.backend_options();
  std::string_view dtype;
  switch (grades.scalar) {
    case Grade_scalar::Int32:
      dtype = "int32";
      break;
    case Grade_scalar::Int64:
      dtype = "int64";
      break;
    case Grade_scalar::Float32:
      dtype = "float32";
      break;
    case Grade_scalar::Float64:
      dtype = "float64";
      break;
  }
  const std::string_view column = options.column == Column_policy::Vector         ? "VECTOR"
                                  : options.column == Column_policy::IntrusiveSet ? "INTRUSIVE_SET"
                                                                                  : "UNORDERED_SET";
  const std::string_view backend = options.kind == Backend_kind::Graph        ? "Graph"
                                   : options.kind == Backend_kind::Cohomology ? "GudhiCohomology"
                                   : options.matrix == Matrix_form::Chain     ? "Clement"
                                                                              : "Matrix";
  return {grades.scalar,
          grades.encoding,
          slicer.get_filtered_complex().is_kcritical(),
          options.vineyard,
          dtype,
          column,
          backend,
          "Contiguous"};
}

template <typename Func>
decltype(auto) visit_slicer(nb::handle input, Func&& func) {
  return std::forward<Func>(func)(*cast_slicer(input));
}

template <typename Func>
decltype(auto) visit_const_slicer(nb::handle input, Func&& func) {
  return std::forward<Func>(func)(static_cast<const Gudhi::multi_persistence::Slicer&>(*cast_slicer(input)));
}

template <typename Func>
decltype(auto) dispatch_simplextree_by_template_id(int template_id, Func&& func) {
  switch (template_id) {
#define MP_SIMPLEXTREE_CASE(desc) \
  case desc::template_id:         \
    return std::forward<Func>(func).template operator()<desc>();
    MP_FOR_EACH_SIMPLEXTREE_DESC(MP_SIMPLEXTREE_CASE)
#undef MP_SIMPLEXTREE_CASE
    default:
      throw nb::type_error("Unknown SimplexTreeMulti template id.");
  }
}

inline bool is_known_simplextree_template_id(int template_id) {
  switch (template_id) {
#define MP_SIMPLEXTREE_CASE(desc) \
  case desc::template_id:         \
    return true;
    MP_FOR_EACH_SIMPLEXTREE_DESC(MP_SIMPLEXTREE_CASE)
#undef MP_SIMPLEXTREE_CASE
    default:
      return false;
  }
}

template <typename Func>
decltype(auto) visit_simplextree_wrapper(const nb::handle& input, Func&& func) {
  return dispatch_simplextree_by_template_id(template_id_of(input), [&]<typename Desc>() -> decltype(auto) {
    return std::forward<Func>(func).template operator()<Desc>(nb::cast<simplextree_wrapper_t<Desc>&>(input));
  });
}

template <typename Func>
decltype(auto) visit_const_simplextree_wrapper(const nb::handle& input, Func&& func) {
  return dispatch_simplextree_by_template_id(template_id_of(input), [&]<typename Desc>() -> decltype(auto) {
    return std::forward<Func>(func).template operator()<Desc>(nb::cast<const simplextree_wrapper_t<Desc>&>(input));
  });
}

inline bool is_simplextree_object(const nb::handle& input) {
  const auto template_id = maybe_template_id_of(input);
  if (!template_id || !is_known_simplextree_template_id(*template_id)) return false;
  return dispatch_simplextree_by_template_id(
      *template_id, [&]<typename Desc>() { return nb::isinstance<simplextree_wrapper_t<Desc>>(input); });
}

}  // namespace multipers::nanobind_helpers
