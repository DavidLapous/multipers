#include "graph_mph0/nanobind_interface.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#include <nanobind/ndarray.h>

#include "ext_interface/contiguous_slicer_bridge.hpp"
#include "ext_interface/nanobind_registry_helpers.hpp"
#include "graph_mph0/graph_input.h"
#include "graph_mph0/slicer_backend.h"
#include "gudhi/Persistence_provider_interface.h"
#include "gudhi/Slicer_interface.h"

namespace nb = nanobind;

namespace mpnb {
namespace {

using multipers::nanobind_helpers::is_slicer_instance;
using multipers::nanobind_helpers::slicer_descriptor;
using multipers::nanobind_helpers::visit_const_slicer;

nb::object graph_mph0_slicer_output(Gudhi::multi_persistence::Slicer::Complex complex,
                                    std::int32_t degree,
                                    bool is_minres) {
  using namespace Gudhi::multi_persistence;
  Backend_options options;
  options.kind = is_minres ? Backend_kind::Matrix : Backend_kind::Graph;
  options.vineyard = !is_minres;
  options.column = Column_policy::UnorderedSet;
  // Minimal resolutions use the RU matrix; presentations use the Graph provider. Both resolve in the core.
  const auto factory = multipers::persistence_provider::backend_factory(options);
  nb::object out = multipers::slicer_bindings::publish(Slicer(std::move(complex), options, factory));
  out.attr("_pres_degree") = nb::int_(degree);
  out.attr("_is_minpres") = nb::bool_(true);
  out.attr("_is_minres") = nb::bool_(is_minres);
  return out;
}

}  // namespace

nb::object graph_mph0_minimal_presentation(const nb::handle& slicer,
                                           std::int32_t degree,
                                           bool full_resolution,
                                           const nb::handle& finite_grid_masks) {
  if (!is_slicer_instance(slicer)) throw nb::type_error("graph expects a Slicer input");
  const std::int32_t dimension_margin = full_resolution ? 2 : 1;
  if (degree < 0 || degree > std::numeric_limits<std::int32_t>::max() - dimension_margin) {
    throw std::invalid_argument("graph degree exceeds output dimension range");
  }
  using GridMask = nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
  std::array<GridMask, 2> masks;
  const bool indexed = !finite_grid_masks.is_none();
  if (indexed) {
    auto axes = nb::cast<nb::sequence>(finite_grid_masks);
    if (nb::len(axes) != 2) throw std::invalid_argument("graph requires exactly two filtration grid axes");
    for (std::size_t p = 0; p < masks.size(); ++p) masks[p] = nb::cast<GridMask>(axes[p], false);
  }
  const auto descriptor = slicer_descriptor(slicer);
  return visit_const_slicer(slicer, [&](const Gudhi::multi_persistence::Slicer& source) -> nb::object {
    const auto num_parameters = source.get_number_of_parameters();
    if (num_parameters != 2 && !(descriptor.is_kcritical && indexed && num_parameters == 0)) {
      throw std::invalid_argument("graph requires exactly two filtration parameters");
    }
    // Shares the immutable payload owners: replacing `source` in place cannot free them while unlocked.
    const Gudhi::multi_persistence::Slicer::Complex snapshot = source.get_filtered_complex();
    const auto topology = snapshot.topology_view();
    const auto grade_view = snapshot.grade_view();
    return multipers::dispatch_slicer_grades(grade_view, [&]<typename Value>(const auto& filtrations) -> nb::object {
      using Output_value = std::conditional_t<std::is_same_v<Value, std::int32_t>, std::int32_t, double>;
      auto complex = [&] {
        nb::gil_scoped_release release;
        const auto dimensions = topology.dimensions;
        if (filtrations.size() != dimensions.size()) {
          throw std::invalid_argument("graph requires one boundary and lifetime row per source cell");
        }
        auto input = multipers::graph_mph0::build_graph_mph0_input(
            dimensions.size(),
            degree,
            [&](std::size_t generator) { return dimensions[generator]; },
            [&](std::size_t generator) {
              return topology.boundary(static_cast<Gudhi::multi_persistence::Cell_id>(generator));
            },
            [&](std::size_t generator) -> std::size_t {
              const auto filtration = filtrations[generator];
              if (descriptor.is_kcritical && filtration.is_plus_inf()) return 0;
              return filtration.num_generators();
            },
            [&](std::size_t generator, std::size_t corner) -> std::optional<multipers::graph_mph0::Grade> {
              const auto filtration = filtrations[generator];
              if (filtration.num_parameters() != 2) {
                throw std::invalid_argument("graph requires exactly two filtration parameters");
              }
              if (descriptor.encoding == Gudhi::multi_persistence::Grade_encoding::Indexed) {
                for (std::size_t p = 0; p < 2; ++p) {
                  const auto coordinate = filtration(corner, p);
                  if (coordinate == Value(-1) || coordinate == Value(-2)) {
                    throw std::invalid_argument("graph requires finite filtration values");
                  }
                }
              }
              multipers::graph_mph0::Grade grade{multipers::graph_mph0::graph_grade_coordinate(filtration(corner, 0)),
                                                 multipers::graph_mph0::graph_grade_coordinate(filtration(corner, 1))};
              if (indexed) {
                for (std::size_t p = 0; p < masks.size(); ++p) {
                  if (!std::isfinite(grade[p]) || grade[p] != std::trunc(grade[p]) || grade[p] < 0 ||
                      grade[p] >= masks[p].shape(0) || !masks[p].data()[static_cast<std::size_t>(grade[p])]) {
                    throw std::invalid_argument("graph requires finite filtration values");
                  }
                }
              }
              return grade;
            },
            /*canonical_lifetimes=*/!descriptor.is_kcritical);
        auto result =
            multipers::graph_mph0::compute(input, multipers::graph_mph0::Compute_options{full_resolution, false});

        constexpr std::size_t max_output_generators = std::numeric_limits<std::uint32_t>::max();
        if (result.beta_0.size() > max_output_generators ||
            result.beta_1.size() > max_output_generators - result.beta_0.size() ||
            result.beta_2.size() > max_output_generators - result.beta_0.size() - result.beta_1.size()) {
          throw std::overflow_error("graph output exceeds uint32 generator capacity");
        }
        const std::size_t num_generators = result.beta_0.size() + result.beta_1.size() + result.beta_2.size();
        std::vector<Output_value> grades;
        std::vector<std::vector<std::uint32_t>> output_boundaries;
        std::vector<int> output_dimensions;
        grades.reserve(2 * num_generators);
        output_boundaries.resize(result.beta_0.size());
        output_boundaries.reserve(num_generators);
        output_dimensions.reserve(num_generators);
        auto append_grades = [&](const auto& values, int dimension) {
          for (const auto& grade : values) {
            grades.push_back(static_cast<Output_value>(grade[0]));
            grades.push_back(static_cast<Output_value>(grade[1]));
            output_dimensions.push_back(dimension);
          }
        };
        append_grades(result.beta_0, degree);
        append_grades(result.beta_1, degree + 1);
        for (const auto& relation : result.relations) {
          if (relation[0] >= result.beta_0.size() || relation[1] >= result.beta_0.size()) {
            throw std::logic_error("graph relation endpoint is out of range");
          }
          output_boundaries.push_back(
              {static_cast<std::uint32_t>(relation[0]), static_cast<std::uint32_t>(relation[1])});
        }
        append_grades(result.beta_2, degree + 2);
        if (result.beta_2.size() != result.syzygies.size()) {
          throw std::logic_error("graph syzygy count does not match beta_2");
        }
        for (const auto& syzygy : result.syzygies) {
          auto& boundary = output_boundaries.emplace_back();
          boundary.reserve(syzygy.size());
          for (const std::size_t relation : syzygy) {
            if (relation >= result.beta_1.size() || relation > max_output_generators - result.beta_0.size()) {
              throw std::overflow_error("graph syzygy boundary index is out of range");
            }
            boundary.push_back(static_cast<std::uint32_t>(result.beta_0.size() + relation));
          }
        }
        return multipers::build_contiguous_slicer_from_owned_output<Output_value>(
            grades, std::size_t(2), std::move(output_boundaries), std::move(output_dimensions));
      }();

      return graph_mph0_slicer_output(std::move(complex), degree, full_resolution);
    });
  });
}

}  // namespace mpnb
