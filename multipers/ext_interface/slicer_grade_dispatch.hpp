#pragma once

#include <utility>

#include <gudhi/Slicer.h>

#include "contiguous_slicer_bridge.hpp"
#include "gudhi/stored_grade_dtypes.h"

// Private to Multipers' Slicer bindings: reading a Slicer's stored grades instantiates only the dtypes enabled in
// this build, so this header needs the generated rows. Raw SDK interfaces (e.g. mpfree, multi_critical) keep only
// contiguous_slicer_bridge.hpp and stay usable from plain source include paths.
namespace multipers {

template <typename Func>
decltype(auto) dispatch_slicer_grades(Gudhi::multi_persistence::Grade_view view, Func&& func) {
  return multipers::stored_grades::dispatch(view.scalar, [&]<typename T>() -> decltype(auto) {
    return std::forward<Func>(func).template operator()<T>(grade_rows_view<T>(view));
  });
}

template <typename Func>
decltype(auto) dispatch_slicer_grades(const Gudhi::multi_persistence::Slicer& slicer, Func&& func) {
  return dispatch_slicer_grades(slicer.grade_view(), std::forward<Func>(func));
}

}  // namespace multipers
