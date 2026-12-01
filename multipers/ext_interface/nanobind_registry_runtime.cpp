#include "ext_interface/nanobind_registry_runtime.hpp"

#include <nanobind/stl/vector.h>
#include <algorithm>
#include <limits>
#include <stdexcept>

#include "Slicer_interface.h"

namespace nb = nanobind;

namespace multipers::nanobind_helpers {
using namespace Gudhi::multi_persistence;

void copy_slicer_python_state(nb::handle source, nb::handle target) {
  multipers::slicer_bindings::copy_metadata(source, target);
}

Multi_parameter_filtered_complex convert_slicer_complex(const Multi_parameter_filtered_complex& source,
                                                        Grade_scalar scalar,
                                                        bool kcritical) {
  auto converted = source.astype(scalar);
  if (converted.is_kcritical() == kcritical) return converted;
  const auto input = converted.grade_view();
  Grade_view replacement = input;
  replacement.storage = kcritical ? Lifetime_storage::MultiCritical : Lifetime_storage::OneCritical;
  std::vector<Chain_offset> offsets;
  if (kcritical) {
    offsets.resize(input.cell_count + 1);
    for (std::size_t cell = 0; cell <= input.cell_count; ++cell) offsets[cell] = cell;
    replacement.cell_corner_offsets = offsets;
    return converted.with_grades(replacement);
  }
  return multipers::slicer_bindings::dispatch_grade_scalar(input, [&]<typename T>() {
    std::vector<T> values;
    values.reserve(input.cell_count * input.num_parameters);
    const auto* payload = static_cast<const T*>(input.values);
    for (std::size_t cell = 0; cell < input.cell_count; ++cell) {
      const auto first = input.cell_corner_offsets[cell];
      const auto count = input.cell_corner_offsets[cell + 1] - first;
      if (count > 1) throw std::invalid_argument("Cannot convert a multicritical lifetime to one-critical storage.");
      if (count) {
        values.insert(
            values.end(), payload + first * input.num_parameters, payload + (first + 1) * input.num_parameters);
      } else {
        const auto infinity = input.encoding == Grade_encoding::Indexed ? T(-2)
                              : std::is_floating_point_v<T>             ? std::numeric_limits<T>::infinity()
                                                                        : std::numeric_limits<T>::max();
        values.insert(values.end(), input.num_parameters, infinity);
      }
    }
    replacement.values = values.data();
    replacement.value_count = values.size();
    replacement.cell_corner_offsets = {};
    return converted.with_grades(replacement);
  });
}

nb::object build_slicer_object_from_complex(nb::handle original,
                                            Multi_parameter_filtered_complex complex,
                                            std::optional<bool> kcritical) {
  const auto& source = *cast_slicer(original);
  complex = convert_slicer_complex(
      complex, source.grade_view().scalar, kcritical.value_or(source.get_filtered_complex().is_kcritical()));
  auto config = multipers::slicer_bindings::instance_config(source);
  config.kcritical = complex.is_kcritical();
  auto output = nb::cast(Slicer(std::move(complex), source.backend_options(), source.backend_factory()));
  multipers::slicer_bindings::initialize_metadata(output, config);
  return output;
}

nb::object convert_slicer(nb::handle source, Grade_scalar scalar, bool kcritical) {
  const auto& native = *cast_slicer(source);
  auto complex = convert_slicer_complex(native.get_filtered_complex(), scalar, kcritical);
  return multipers::slicer_bindings::publish(
      Slicer(std::move(complex), native.backend_options(), native.backend_factory()), &native);
}

BifiltrationMinpresDegreeBlock extract_bifiltration_minpres_degree_block(nb::handle source, int degree) {
  return extract_bifiltration_minpres_degree_block(*cast_slicer(source), degree);
}

BifiltrationMinpresDegreeBlock extract_bifiltration_minpres_degree_block(const Slicer& source, int degree) {
  if (degree < 0) throw std::runtime_error("Expected a minimal-presentation slicer.");
  if (source.get_number_of_parameters() != 2)
    throw std::runtime_error("Only 2-parameter minimal-presentation slicers are supported.");
  const auto dimensions = source.get_dimensions();
  if (!std::is_sorted(dimensions.begin(), dimensions.end()))
    throw std::runtime_error("Minimal-presentation generators must be ordered by degree.");
  BifiltrationMinpresDegreeBlock output;
  output.degree = degree;
  const auto object = nb::find(&source);
  if (object.is_valid() && nb::hasattr(object, "filtration_grid"))
    output.filtration_grid = object.attr("filtration_grid");
  output.is_squeezed = has_nonempty_filtration_grid(output.filtration_grid);
  output.row_begin = std::lower_bound(dimensions.begin(), dimensions.end(), degree) - dimensions.begin();
  output.row_end = std::lower_bound(dimensions.begin(), dimensions.end(), degree + 1) - dimensions.begin();
  output.col_end = std::lower_bound(dimensions.begin(), dimensions.end(), degree + 2) - dimensions.begin();
  const auto encoding = source.grade_view().encoding;
  dispatch_slicer_grades(source, [&]<typename T>(const auto& grades) {
    auto grade = [&](std::size_t cell) {
      if (grades[cell].num_generators() != 1)
        throw std::runtime_error("Minimal-presentation generators must have one grade.");
      return std::pair{checked_provider_double(grades[cell](0, 0), encoding),
                       checked_provider_double(grades[cell](0, 1), encoding)};
    };
    output.row_grades.reserve(output.row_end - output.row_begin);
    for (std::size_t cell = output.row_begin; cell < output.row_end; ++cell) output.row_grades.push_back(grade(cell));
    output.relation_grades.reserve(output.col_end - output.row_end);
    output.relation_boundaries.reserve(output.col_end - output.row_end);
    for (std::size_t cell = output.row_end; cell < output.col_end; ++cell) {
      output.relation_grades.push_back(grade(cell));
      auto& boundary = output.relation_boundaries.emplace_back();
      const auto faces = source.get_boundary(static_cast<Cell_id>(cell));
      boundary.reserve(faces.size());
      for (const auto face : faces) {
        if (!std::in_range<int>(face)) throw std::overflow_error("Relation boundary index exceeds int range.");
        boundary.push_back(static_cast<int>(face));
      }
    }
  });
  return output;
}

BifiltrationMinpresDegreeBlock extract_graphcode_minpres_degree_block(nb::handle slicer) {
  const auto& native = *cast_slicer(slicer);
  const int degree = nb::cast<int>(slicer.attr("minpres_degree"));
  if (degree < 0) {
    throw std::runtime_error("graphcode expects a minimal-presentation slicer.");
  }
  if (native.get_number_of_parameters() != 2) {
    throw std::runtime_error("graphcode expects a 2-parameter minimal-presentation slicer.");
  }
  return extract_bifiltration_minpres_degree_block(slicer, degree);
}

BifiltrationMinpresDegreeBlock extract_skyscraper_minpres_degree_block(nb::handle object) {
  const auto& slicer = nb::cast<const Gudhi::multi_persistence::Slicer&>(object);
  const int degree = nb::cast<int>(object.attr("_pres_degree"));
  if (degree < 0 || slicer.get_number_of_parameters() != 2 || slicer.get_filtered_complex().is_kcritical())
    throw std::invalid_argument("Each summand must be a one-critical 2D minimal presentation.");
  if (multipers::nanobind_helpers::has_nonempty_filtration_grid(object.attr("filtration_grid")) ||
      slicer.grade_view().encoding == Gudhi::multi_persistence::Grade_encoding::Indexed)
    throw std::invalid_argument("Summand coordinates must be unsqueezed physical coordinates.");
  return extract_bifiltration_minpres_degree_block(slicer, degree);
}

bool is_native_slicer(nb::handle input) { return is_slicer_instance(input); }

std::vector<std::vector<int>> localize_degree_block_relation_boundaries(const BifiltrationMinpresDegreeBlock& block) {
  std::vector<std::vector<int>> output;
  output.reserve(block.relation_boundaries.size());
  for (const auto& relation : block.relation_boundaries) {
    auto& localized = output.emplace_back();
    localized.reserve(relation.size());
    for (const auto face : relation) {
      if (face < 0 || static_cast<std::size_t>(face) < block.row_begin ||
          static_cast<std::size_t>(face) >= block.row_end)
        throw std::runtime_error(
            "Invalid minimal presentation slicer: relation boundaries must reference degree-d generators only.");
      localized.push_back(static_cast<int>(static_cast<std::size_t>(face) - block.row_begin));
    }
  }
  return output;
}

}  // namespace multipers::nanobind_helpers
