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

multipers::nanobind_helpers::BifiltrationMinpresDegreeBlock build_input_from_slicer(const nb::object& target) {
  const int degree = nb::cast<int>(target.attr("minpres_degree"));
  if (degree < 0) {
    throw std::runtime_error("AIDA takes a minimal presentation as an input.");
  }
  if (multipers::nanobind_helpers::cast_slicer(target)->get_number_of_parameters() != 2) {
    throw std::runtime_error("AIDA is only compatible with 2-parameter minimal presentations.");
  }
  return multipers::nanobind_helpers::extract_bifiltration_minpres_degree_block(target, degree);
}

template <typename Summand>
nb::object summand_to_slicer(nb::object target,
                             const Summand& summand,
                             int degree,
                             bool is_squeezed,
                             const nb::object& filtration_grid) {
  const std::size_t num_rows = summand.row_degrees.size();
  std::vector<int> dimensions(num_rows + summand.col_degrees.size());
  std::fill_n(dimensions.begin(), num_rows, degree);
  std::fill(dimensions.begin() + static_cast<std::ptrdiff_t>(num_rows), dimensions.end(), degree + 1);

  std::vector<std::vector<int>> boundaries(dimensions.size());
  for (int i = 0; i < summand.get_num_cols(); ++i) {
    const auto& column = summand.column(i);
    boundaries[num_rows + static_cast<std::size_t>(i)].assign(column.begin(), column.end());
  }

  std::vector<std::pair<double, double>> filtration_values;
  filtration_values.reserve(dimensions.size());
  for (const auto& grade : summand.row_degrees) filtration_values.emplace_back(grade[0], grade[1]);
  for (const auto& grade : summand.col_degrees) filtration_values.emplace_back(grade[0], grade[1]);

  nb::object compact_grid = nb::none();
  if (is_squeezed) {
    auto usedCoordinates =
        Gudhi::multi_persistence::detail::Compacted_squeezed_filtration_grid::collect_used_squeezed_coordinates(
            filtration_values);
    Gudhi::multi_persistence::detail::Compacted_squeezed_filtration_grid compact(filtration_grid, usedCoordinates);
    compact_grid = compact.filtrationGrid;
    for (auto& degree : filtration_values) {
      degree.first = compact.remap_squeezed_coordinate(degree.first, 0);
      degree.second = compact.remap_squeezed_coordinate(degree.second, 1);
    }
  }

  auto complex = multipers::build_contiguous_f64_slicer_from_output(filtration_values, boundaries, dimensions);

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
        auto prepared = mpaida::build_input_from_slicer(target);

        aida::AIDA_functor<> functor;
        functor.config.show_info = verbose;
        functor.config.sort_output = false;
        functor.config.sort = sort;
        functor.config.progress = progress;
        auto output = multipers::decompose_aida(
            functor, prepared.relation_grades, prepared.row_grades, prepared.relation_boundaries);

        nb::list out;
        for (const auto& summand : output) {
          nb::object slicer = mpaida::summand_to_slicer(
              target, summand, prepared.degree, prepared.is_squeezed, prepared.filtration_grid);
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
