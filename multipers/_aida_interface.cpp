#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ext_interface/aida_interface.hpp"

#if !MULTIPERS_DISABLE_AIDA_INTERFACE
#include "interface_helper_structs.h"
#include "ext_interface/nanobind_registry_runtime.hpp"
#endif

namespace nb = nanobind;
using namespace nb::literals;

#if !MULTIPERS_DISABLE_AIDA_INTERFACE
namespace mpaida {

int minpres_degree_of(const nb::object& target) {
  const int degree = nb::cast<int>(target.attr("minpres_degree"));
  if (degree < 0) {
    throw std::runtime_error("AIDA takes a minimal presentation as an input.");
  }
  if (multipers::nanobind_helpers::cast_slicer(target)->get_number_of_parameters() != 2) {
    throw std::runtime_error("AIDA is only compatible with 2-parameter minimal presentations.");
  }
  return degree;
}

template <typename Summand>
nb::object summand_to_slicer(nb::object target,
                             const Summand& summand,
                             int degree,
                             bool is_squeezed,
                             const nb::object& filtration_grid) {
  multipers::packed_bigraded_output output(summand, degree);

  nb::object compact_grid = nb::none();
  if (is_squeezed) {
    auto usedCoordinates =
        Gudhi::multi_persistence::detail::Compacted_squeezed_filtration_grid::collect_used_squeezed_coordinates(
            output.grades);
    Gudhi::multi_persistence::detail::Compacted_squeezed_filtration_grid compact(filtration_grid, usedCoordinates);
    compact_grid = compact.filtrationGrid;
    for (std::size_t i = 0; i < output.grades.size(); ++i)
      output.grades[i] = compact.remap_squeezed_coordinate(output.grades[i], i % 2);
  }

  auto complex = std::move(output).publish();

  nb::object out = multipers::nanobind_helpers::build_slicer_object_from_complex(target, std::move(complex));
  out.attr("_pres_degree") = degree;
  out.attr("_is_minpres") = true;
  out.attr("_is_minres") = false;
  if (is_squeezed) {
    out.attr("filtration_grid") = compact_grid;
  }
  return out;
}

}  // namespace mpaida
#endif

NB_MODULE(_aida_interface, m) {
  auto available = []() {
#if MULTIPERS_DISABLE_AIDA_INTERFACE
    return false;
#else
    return true;
#endif
  };
  m.def("_is_available", available);
  m.def("available", available);
  m.def("require", [available]() {
    if (!available()) {
      throw std::runtime_error(
          "AIDA interface is not available in this build. Rebuild multipers with AIDA support to enable this backend.");
    }
  });

  m.def(
      "aida",
      [](nb::object s, bool sort, bool verbose, bool progress) {
#if MULTIPERS_DISABLE_AIDA_INTERFACE
        throw std::runtime_error("AIDA interface is disabled at compile time.");
#else
        const auto& native = *multipers::nanobind_helpers::cast_slicer(s);
        nb::object target = s;
        if (sort) {
          auto permuted = Gudhi::multi_persistence::build_permuted_slicer(native).first;
          target = nb::cast(std::move(permuted));
          multipers::nanobind_helpers::copy_slicer_python_state(s, target);
        }
        const int degree = mpaida::minpres_degree_of(target);
        const nb::object filtration_grid =
            nb::hasattr(target, "filtration_grid") ? nb::object(target.attr("filtration_grid")) : nb::none();
        const bool is_squeezed = multipers::nanobind_helpers::has_nonempty_filtration_grid(filtration_grid);

        aida::AIDA_functor<> functor;
        functor.config.show_info = verbose;
        functor.config.sort_output = false;
        functor.config.sort = sort;
        functor.config.progress = progress;
        auto output = multipers::decompose_aida(functor, *multipers::nanobind_helpers::cast_slicer(target), degree);

        nb::list out;
        for (const auto& summand : output) {
          nb::object slicer = mpaida::summand_to_slicer(target, summand, degree, is_squeezed, filtration_grid);
          out.append(slicer);
        }
        return out;
#endif
      },
      "s"_a,
      "sort"_a = true,
      "verbose"_a = false,
      "progress"_a = false);
}
