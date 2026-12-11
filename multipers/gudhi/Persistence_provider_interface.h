#ifndef MP_PERSISTENCE_PROVIDER_INTERFACE_H_INCLUDED
#define MP_PERSISTENCE_PROVIDER_INTERFACE_H_INCLUDED

#include <optional>
#include <span>
#include <string_view>

#include <gudhi/Multi_persistence/Persistence_backend.h>

// Multipers' persistence-backend choices, shared by the legacy Slicer and the experimental persistence session. GUDHI
// only receives a row's typed factory; the provider name, column, vineyard mode and pickled matrix form are Multipers
// data, read from the row by parsing, properties, `available_*` and pickles. Physical grade dtype and lifetime
// container stay at each caller's boundary.
namespace multipers::persistence_provider {

using Gudhi::multi_persistence::Backend_factory;

struct Backend {
  std::string_view name;  // display spelling: "Matrix", "Clement", "Graph" or "GudhiCohomology"
  // Gudhi::persistence_matrix::Column_types identifier of a Matrix or Clement row, e.g. "UNORDERED_SET"; Graph and
  // GudhiCohomology have no column.
  std::optional<std::string_view> column;
  bool vineyard;
  int matrix_form;  // pickled `_matrix_form`: 2 for the Clement chain matrix, otherwise 1 (RU)
  Backend_factory factory;
};

// The rows below are defined by libmultipers_core (Persistence_provider_interface.cpp), which instantiates every
// factory they reference; other images reach them through these functions, never through data symbols. Call them at
// construction, deserialization or description, never in query loops.

// Every enabled row, in display order.
std::span<const Backend> backends();
// The row of GUDHI's standalone default, `Slicer(complex)`: Matrix with UNORDERED_SET columns and no vineyard.
const Backend& default_backend();
// The row selected by a case-insensitive provider name, a vineyard mode and, for a provider with columns, a
// case-insensitive column, UNORDERED_SET when omitted. Graph and GudhiCohomology have one row per mode and ignore the
// column. An unknown or disabled name, mode or column throws std::invalid_argument naming the request; nothing falls
// back to another row.
const Backend& backend(std::string_view name, std::optional<std::string_view> column, bool vineyard);
// The row whose factory a worker carries. A factory outside these rows (e.g. a GUDHI default factory instantiated by
// another image) throws std::invalid_argument.
const Backend& backend(Backend_factory factory);

}  // namespace multipers::persistence_provider
#endif
