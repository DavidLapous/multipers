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

// Graph and GudhiCohomology have no column choice.
constexpr Backend graph_row(bool vineyard) {
  return {"Graph",
          std::nullopt,
          vineyard,
          1,
          vineyard ? make_graph_vineyard_persistence_backend : make_graph_persistence_backend};
}

constexpr Backend cohomology_row() {
  return {"GudhiCohomology", std::nullopt, false, 1, make_cohomology_persistence_backend};
}

// The enabled rows, selected by PERSISTENCE_BACKENDS and COLUMN_TYPES in options.py and emitted by
// tools/tempita_grid_gen.py. Display order: it is the order of `available_columns` and `available_pers_backend`.
constexpr Backend rows[] = {
#include "persistence_backends.inc"
};

// The column of an omitted request to a provider with columns; options.py requires it.
constexpr std::string_view default_column = "UNORDERED_SET";

bool same_name(std::string_view a, std::string_view b) {
  return std::ranges::equal(a, b, [](unsigned char x, unsigned char y) { return std::tolower(x) == std::tolower(y); });
}

std::string lowercase(std::string_view name) {
  std::string result(name);
  for (char& c : result) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return result;
}

// "'matrix', 'clement', 'graph' or 'gudhicohomology'": the distinct enabled names, in display order.
std::string name_listing() {
  std::vector<std::string_view> names;
  for (const auto& row : rows)
    if (std::ranges::find(names, row.name) == names.end()) names.push_back(row.name);
  std::string result;
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (i) result += i + 1 == names.size() ? " or " : ", ";
    result += "'" + lowercase(names[i]) + "'";
  }
  return result;
}

}  // namespace

std::span<const Backend> backends() { return rows; }

const Backend& default_backend() {
  static const Backend& row = backend("Matrix", std::nullopt, false);
  return row;
}

const Backend& backend(std::string_view name, std::optional<std::string_view> column, bool vineyard) {
  const auto requested = column.value_or(default_column);
  const Backend* named = nullptr;
  const Backend* moded = nullptr;
  for (const auto& row : rows) {
    if (!same_name(row.name, name)) continue;
    named = &row;
    if (row.vineyard != vineyard) continue;
    // A provider without columns has one row per mode, whatever column a caller supplies or inherits.
    if (!row.column) return row;
    moded = &row;
    if (same_name(*row.column, requested)) return row;
  }
  if (!named)
    throw std::invalid_argument("Unknown persistence backend '" + std::string(name) + "'; expected " + name_listing() +
                                " (case-insensitive).");
  const std::string display(named->name);
  if (!moded)
    throw std::invalid_argument(vineyard ? display + " does not support vineyards; pass vineyard=False."
                                         : display + " requires vineyard persistence; pass vineyard=True.");
  std::string expected;
  for (const auto& row : rows)
    if (row.name == named->name && row.vineyard == vineyard)
      expected += (expected.empty() ? "" : ", ") + std::string(*row.column);
  throw std::invalid_argument(display + (vineyard ? " with" : " without") + " vineyard persistence does not support '" +
                              std::string(requested) + "' columns in this build; expected " + expected + ".");
}

const Backend& backend(Backend_factory factory) {
  for (const auto& row : rows)
    if (row.factory == factory) return row;
  throw std::invalid_argument("This persistence backend factory is not a backend row of libmultipers_core.");
}

}  // namespace multipers::persistence_provider
