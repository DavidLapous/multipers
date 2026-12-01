#pragma once

#include <nanobind/nanobind.h>

#include <cstddef>
#include <utility>
#include <vector>

// Minimal-presentation degree block for clients that only read it: STL + nanobind, no native Slicer type.
// Everything that needs the complete Slicer is defined in nanobind_registry_runtime.cpp.
namespace multipers::nanobind_helpers {

struct BifiltrationMinpresDegreeBlock {
  int degree = -1;
  nanobind::object filtration_grid = nanobind::none();
  bool is_squeezed = false;
  std::size_t row_begin = 0;
  std::size_t row_end = 0;
  std::size_t col_end = 0;
  std::vector<std::pair<double, double>> row_grades;
  std::vector<std::pair<double, double>> relation_grades;
  std::vector<std::vector<int>> relation_boundaries;
};

// Graphcode input checks (native Slicer, `minpres_degree`, 2 parameters), then the block of that degree.
BifiltrationMinpresDegreeBlock extract_graphcode_minpres_degree_block(nanobind::handle slicer);
// Skyscraper summand checks (one-critical 2D minimal presentation, unsqueezed physical coordinates), then the block.
BifiltrationMinpresDegreeBlock extract_skyscraper_minpres_degree_block(nanobind::handle summand);
// Whether `input` is a native Slicer instance.
bool is_native_slicer(nanobind::handle input);
std::vector<std::vector<int>> localize_degree_block_relation_boundaries(const BifiltrationMinpresDegreeBlock& block);

}  // namespace multipers::nanobind_helpers
