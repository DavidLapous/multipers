#ifndef MULTIPERS_GUDHI_MODULE_CORNERS_HPP
#define MULTIPERS_GUDHI_MODULE_CORNERS_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>

#include "gudhi/Module_interface.h"

namespace multipers {

template <typename T>
using CpuCornerArray = nanobind::ndarray<const T, nanobind::ndim<2>, nanobind::c_contig, nanobind::device::cpu>;
template <typename T>
using CpuCornerIndexArray = nanobind::ndarray<const T, nanobind::ndim<1>, nanobind::c_contig, nanobind::device::cpu>;

template <class Array>
void check_corner_alignment(const Array& array) {
  using Value = std::remove_cv_t<std::remove_pointer_t<decltype(array.data())>>;
  if (reinterpret_cast<std::uintptr_t>(array.data()) % alignof(Value))
    throw std::invalid_argument("Input arrays must be naturally aligned.");
}

// The public array transport is copied into native antichains, never Python summands.
template <typename T, typename Degree>
Gudhi::multi_persistence::Module_interface<T> module_from_corners(CpuCornerArray<T> births,
                                                                  CpuCornerArray<T> deaths,
                                                                  CpuCornerIndexArray<std::uint64_t> birth_offsets,
                                                                  CpuCornerIndexArray<std::uint64_t> death_offsets,
                                                                  CpuCornerIndexArray<Degree> degrees,
                                                                  bool upper_open,
                                                                  std::optional<CpuCornerArray<T>> box) {
  static_assert(std::is_floating_point_v<T>);
  using Interface = Gudhi::multi_persistence::Module_interface<T>;
  using Module = Gudhi::multi_persistence::Module<T>;
  using Summand = typename Module::Summand_t;
  nanobind::gil_scoped_release release;
  check_corner_alignment(births);
  check_corner_alignment(deaths);
  check_corner_alignment(birth_offsets);
  check_corner_alignment(death_offsets);
  check_corner_alignment(degrees);
  if (box) check_corner_alignment(*box);

  const auto p = births.shape(1);
  const auto n = degrees.shape(0);
  const auto int_max = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (p == 0 || p > int_max || deaths.shape(1) != p)
    throw std::invalid_argument("Birth and death arrays must have the same positive number of parameters.");
  if (n > int_max) throw std::length_error("The number of summands exceeds the native index range.");
  auto validate_offsets = [n, int_max](const auto& offsets, std::size_t rows) {
    if (offsets.shape(0) != n + 1 || offsets.data()[0] != 0 || offsets.data()[n] != rows)
      throw std::invalid_argument("Corner offsets must have length n+1, start at zero and end at the number of rows.");
    for (std::size_t i = 0; i < n; ++i) {
      const auto first = offsets.data()[i], last = offsets.data()[i + 1];
      if (first > last) throw std::invalid_argument("Corner offsets must be nondecreasing.");
      if (first == last)
        throw std::invalid_argument("Each summand needs at least one birth and one death corner; omit empty summands.");
      if (last - first > int_max) throw std::length_error("A summand's corner count exceeds the native index range.");
    }
  };
  validate_offsets(birth_offsets, births.shape(0));
  validate_offsets(death_offsets, deaths.shape(0));
  for (std::size_t i = 0; i < n; ++i) {
    if (degrees.data()[i] < 0 || degrees.data()[i] > std::numeric_limits<int>::max())
      throw std::invalid_argument("Degrees must be nonnegative int32 values.");
  }

  std::vector<T> plot_box(2 * p);
  if (box) {
    if (box->shape(0) != 2 || box->shape(1) != p)
      throw std::invalid_argument("Box must have shape (2, num_parameters).");
    for (std::size_t j = 0; j < p; ++j) {
      const T lower = box->data()[j], upper = box->data()[p + j];
      if (!std::isfinite(lower) || !std::isfinite(upper) || lower > upper)
        throw std::invalid_argument("Box must have finite, ordered lower and upper coordinates.");
      plot_box[j] = lower;
      plot_box[p + j] = upper;
    }
  } else {
    std::fill(plot_box.begin(), plot_box.begin() + p, std::numeric_limits<T>::infinity());
    std::fill(plot_box.begin() + p, plot_box.end(), -std::numeric_limits<T>::infinity());
  }
  auto inspect = [&](const auto& corners) {
    for (std::size_t row = 0; row < corners.shape(0); ++row) {
      for (std::size_t j = 0; j < p; ++j) {
        const T value = corners.data()[row * p + j];
        if (std::isnan(value)) throw std::invalid_argument("Corners must not contain NaN.");
        if (!box && std::isfinite(value)) {
          plot_box[j] = std::min(plot_box[j], value);
          plot_box[p + j] = std::max(plot_box[p + j], value);
        }
      }
    }
  };
  inspect(births);
  inspect(deaths);
  if (!box) {
    for (std::size_t j = 0; j < p; ++j) {
      if (!std::isfinite(plot_box[j])) {
        // A display extent for an axis with no finite corners, not support clipping.
        plot_box[j] = 0;
        plot_box[p + j] = 1;
      } else if (plot_box[j] == plot_box[p + j]) {
        T upper = plot_box[j] + T(1);
        if (!std::isfinite(upper) || upper == plot_box[j])
          upper = std::nextafter(plot_box[j], std::numeric_limits<T>::infinity());
        if (std::isfinite(upper))
          plot_box[p + j] = upper;
        else
          plot_box[j] = std::nextafter(plot_box[j], -std::numeric_limits<T>::infinity());
      }
    }
  }

  Module module;
  module.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto b0 = birth_offsets.data()[i] * p, b1 = birth_offsets.data()[i + 1] * p;
    const auto d0 = death_offsets.data()[i] * p, d1 = death_offsets.data()[i + 1] * p;
    typename Summand::Births positive(births.data() + b0, births.data() + b1, static_cast<int>(p));
    typename Summand::Deaths negative(deaths.data() + d0, deaths.data() + d1, static_cast<int>(p));
    positive.simplify();
    negative.simplify();
    const auto nbirths = positive.num_generators(), ndeaths = negative.num_generators();
    std::vector<bool> live_birth(nbirths, false), live_death(ndeaths, false);
    for (std::size_t bi = 0; bi < nbirths; ++bi) {
      for (std::size_t di = 0; di < ndeaths; ++di) {
        bool overlaps = true;
        for (std::size_t j = 0; j < p; ++j) {
          const T birth = positive(bi, j), death = negative(di, j);
          if ((upper_open ? !(birth < death) : !(birth <= death)) || birth == std::numeric_limits<T>::infinity() ||
              death == -std::numeric_limits<T>::infinity()) {
            overlaps = false;
            break;
          }
        }
        if (overlaps) {
          live_birth[bi] = true;
          live_death[di] = true;
        }
      }
    }
    const auto active_birth_count = static_cast<std::size_t>(std::count(live_birth.begin(), live_birth.end(), true));
    const auto active_death_count = static_cast<std::size_t>(std::count(live_death.begin(), live_death.end(), true));
    if (!active_birth_count)
      throw std::invalid_argument("Each summand must have nonempty support; omit empty summands.");
    // Ordinary inputs already have only live corners; do not copy them a second time.
    if (active_birth_count != nbirths) {
      std::vector<T> active;
      active.reserve(active_birth_count * p);
      for (std::size_t bi = 0; bi < nbirths; ++bi)
        if (live_birth[bi])
          for (std::size_t j = 0; j < p; ++j) active.push_back(positive(bi, j));
      positive = typename Summand::Births(active.begin(), active.end(), static_cast<int>(p));
    }
    if (active_death_count != ndeaths) {
      std::vector<T> active;
      active.reserve(active_death_count * p);
      for (std::size_t di = 0; di < ndeaths; ++di)
        if (live_death[di])
          for (std::size_t j = 0; j < p; ++j) active.push_back(negative(di, j));
      negative = typename Summand::Deaths(active.begin(), active.end(), static_cast<int>(p));
    }
    Summand summand(std::move(positive), std::move(negative), static_cast<int>(degrees.data()[i]));
    summand.set_upper_open(upper_open);
    module.add_summand(std::move(summand));
  }
  return Interface(std::move(module), std::move(plot_box));
}

}  // namespace multipers
#endif
