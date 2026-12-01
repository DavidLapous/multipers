// The persistence-backend rows of Multipers, compiled into libmultipers_core.
//
// Every row's factory is instantiated here and nowhere else in Multipers; workers then call only the factory of their
// row. Lookups run once, at construction, deserialization or description.
#include "Persistence_provider_interface.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>
#include <vector>

#include <gudhi/persistence_matrix_options.h>
#include <gudhi/Multi_persistence/Persistence_backend_matrix.h>
#include <gudhi/Multi_persistence/Persistence_backend_vineyard.h>
#include <gudhi/Multi_persistence/Persistence_interface_cohomology.h>

#include "graph_mph0/slicer_backend.h"

namespace multipers::persistence_provider {

namespace {

using Gudhi::multi_persistence::make_cohomology_persistence_backend;
using Gudhi::multi_persistence::make_matrix_persistence_backend;
using Gudhi::multi_persistence::make_vineyard_persistence_backend;
using Gudhi::multi_persistence::Matrix_form;
using Gudhi::persistence_matrix::Column_types;
using multipers::graph_mph0::make_graph_persistence_backend;
using multipers::graph_mph0::make_graph_vineyard_persistence_backend;

// Matrix rows reduce the RU form; Clement rows the chain form, with vineyard updates only. `_matrix_form` pickles it.
template <Column_types Column>
constexpr Backend matrix_row(std::string_view column, bool vineyard) {
  return {"Matrix",
          column,
          vineyard,
          1,
          vineyard ? make_vineyard_persistence_backend<Column, Matrix_form::RU>
                   : make_matrix_persistence_backend<Column, Matrix_form::RU>};
}

template <Column_types Column>
constexpr Backend clement_row(std::string_view column) {
  return {"Clement", column, true, 2, make_vineyard_persistence_backend<Column, Matrix_form::Chain>};
}

// Graph and GudhiCohomology ignore the column choice and are listed with UNORDERED_SET columns only.
constexpr Backend graph_row(bool vineyard) {
  return {"Graph",
          "UNORDERED_SET",
          vineyard,
          1,
          vineyard ? make_graph_vineyard_persistence_backend : make_graph_persistence_backend};
}

constexpr Backend cohomology_row() {
  return {"GudhiCohomology", "UNORDERED_SET", false, 1, make_cohomology_persistence_backend};
}

// The enabled rows, selected by PERSISTENCE_BACKENDS and COLUMN_TYPES in options.py and emitted by
// tools/tempita_grid_gen.py. Display order: it is the order of `available_columns` and `available_pers_backend`.
constexpr Backend rows[] = {
#include "persistence_backends.inc"
};

bool same_name(std::string_view a, std::string_view b) {
  return std::ranges::equal(a, b, [](unsigned char x, unsigned char y) { return std::tolower(x) == std::tolower(y); });
}

std::string lowercase(std::string_view name) {
  std::string result(name);
  for (char& c : result) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return result;
}

// E.g. "'matrix', 'clement', 'graph' or 'gudhicohomology'": the distinct enabled values of a field, in display order.
std::string listing(std::string_view Backend::* field, bool lower) {
  std::vector<std::string_view> values;
  for (const auto& row : rows)
    if (std::ranges::find(values, row.*field) == values.end()) values.push_back(row.*field);
  std::string result;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) result += i + 1 == values.size() ? " or " : ", ";
    result += "'" + (lower ? lowercase(values[i]) : std::string(values[i])) + "'";
  }
  return result;
}

}  // namespace

std::span<const Backend> backends() { return rows; }

const Backend& default_backend() {
  static const Backend& row = backend("Matrix", "UNORDERED_SET", false);
  return row;
}

const Backend& backend(std::string_view name, std::string_view column, bool vineyard) {
  const Backend* named = nullptr;
  const Backend* moded = nullptr;
  for (const auto& row : rows) {
    if (!same_name(row.name, name)) continue;
    named = &row;
    if (row.vineyard != vineyard) continue;
    moded = &row;
    if (same_name(row.column, column)) return row;
  }
  if (!named)
    throw std::invalid_argument("Unknown persistence backend '" + std::string(name) + "'; expected " +
                                listing(&Backend::name, true) + " (case-insensitive).");
  const std::string display(named->name);
  if (!moded)
    throw std::invalid_argument(vineyard ? display + " does not support vineyards; pass vineyard=False."
                                         : display + " requires vineyard persistence; pass vineyard=True.");
  std::string columns;
  for (const auto& row : rows)
    if (row.name == named->name && row.vineyard == vineyard)
      columns += (columns.empty() ? "" : ", ") + std::string(row.column);
  throw std::invalid_argument(display + (vineyard ? " with" : " without") + " vineyard persistence does not support '" +
                              std::string(column) + "' columns in this build; expected " + columns + ".");
}

void require_column(std::string_view column) {
  for (const auto& row : rows)
    if (same_name(row.column, column)) return;
  throw std::invalid_argument("Unimplemented slicer column policy '" + std::string(column) + "'; expected " +
                              listing(&Backend::column, false) + " (case-insensitive).");
}

const Backend& backend(Backend_factory factory) {
  for (const auto& row : rows)
    if (row.factory == factory) return row;
  throw std::invalid_argument("This persistence backend factory is not a backend row of libmultipers_core.");
}

}  // namespace multipers::persistence_provider
