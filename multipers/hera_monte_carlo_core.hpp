#pragma once

#include <cstddef>
#include <limits>
#include <vector>

#include <gudhi/Slicer.h>

namespace multipers::core {

std::vector<double> monte_carlo_bottleneck_distances_on_lines(const Gudhi::multi_persistence::Slicer& left,
                                                              const Gudhi::multi_persistence::Slicer& right,
                                                              const double* basepoints,
                                                              const double* directions,
                                                              std::size_t num_lines,
                                                              std::size_t num_parameters,
                                                              int degree,
                                                              double delta,
                                                              bool ignore_infinite_filtration_values = true,
                                                              bool parallel_lines = true);

std::vector<double> monte_carlo_wasserstein_distances_on_lines(
    const Gudhi::multi_persistence::Slicer& left,
    const Gudhi::multi_persistence::Slicer& right,
    const double* basepoints,
    const double* directions,
    std::size_t num_lines,
    std::size_t num_parameters,
    int degree,
    double order,
    double internal_p = std::numeric_limits<double>::infinity(),
    double delta = 0.01,
    bool ignore_infinite_filtration_values = true,
    bool parallel_lines = true);

}  // namespace multipers::core
