#ifndef MP_PERSISTENCE_PROVIDER_INTERFACE_H_INCLUDED
#define MP_PERSISTENCE_PROVIDER_INTERFACE_H_INCLUDED

#include <array>
#include <cctype>
#include <stdexcept>
#include <string>
#include <string_view>

#include <gudhi/Multi_persistence/Persistence_backend.h>
#include "graph_mph0/slicer_backend.h"

// Multipers persistence-provider resolution shared by the legacy Slicer and the
// experimental persistence session. It owns provider names, the native kind and
// matrix form, the vineyard policy and the factory. Physical grade dtype, lifetime
// container and column choices stay at each caller's boundary.
namespace multipers::persistence_provider {

using Gudhi::multi_persistence::Backend_factory;
using Gudhi::multi_persistence::Backend_kind;
using Gudhi::multi_persistence::Backend_options;
using Gudhi::multi_persistence::Column_policy;
using Gudhi::multi_persistence::Matrix_form;

// Canonical lowercase spellings; resolution compares names case-insensitively.
inline constexpr std::array<std::string_view, 4> provider_names = {"matrix", "clement", "graph", "gudhicohomology"};

inline std::string lowercase_name(std::string name) {
  for (char& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return name;
}

// Selects kind, matrix form and vineyard mode. Column policy keeps its default;
// callers set it explicitly. Policy violations never fall back to another provider.
inline Backend_options resolve_backend(const std::string& requested, bool vineyard) {
  const auto name = lowercase_name(requested);
  Backend_options options;
  options.vineyard = vineyard;
  if (name == "matrix") {
    options.kind = Backend_kind::Matrix;
  } else if (name == "clement") {
    if (!vineyard) throw std::invalid_argument("Clement requires vineyard persistence; pass vineyard=True.");
    options.kind = Backend_kind::Matrix;
    options.matrix = Matrix_form::Chain;
  } else if (name == "graph") {
    options.kind = Backend_kind::Graph;
  } else if (name == "gudhicohomology") {
    if (vineyard) throw std::invalid_argument("GudhiCohomology does not support vineyards; pass vineyard=False.");
    options.kind = Backend_kind::Cohomology;
  } else {
    throw std::invalid_argument("Unknown persistence backend '" + requested +
                                "'; expected 'matrix', 'clement', 'graph' or 'gudhicohomology' (case-insensitive).");
  }
  return options;
}

// The one runtime options resolver, compiled into libmultipers_core (Persistence_provider_interface.cpp): typed
// GUDHI Matrix/vineyard/cohomology factories, and the Graph provider owned by Multipers. Call it once per worker
// construction or deserialization, never in query loops. Invalid options throw std::invalid_argument with the
// historical messages; GUDHI itself ships no runtime dispatch table.
Backend_factory backend_factory(const Backend_options& options);

// Legacy Slicer display spelling of the selected provider.
inline const char* provider_name(const Backend_options& options) {
  if (options.kind == Backend_kind::Graph) return "Graph";
  if (options.kind == Backend_kind::Cohomology) return "GudhiCohomology";
  return options.matrix == Matrix_form::Chain ? "Clement" : "Matrix";
}

// Canonical lowercase spelling, accepted unchanged by resolve_backend.
inline const char* canonical_provider_name(const Backend_options& options) {
  if (options.kind == Backend_kind::Graph) return "graph";
  if (options.kind == Backend_kind::Cohomology) return "gudhicohomology";
  return options.matrix == Matrix_form::Chain ? "clement" : "matrix";
}

inline const char* canonical_column_name(Column_policy column) {
  switch (column) {
    case Column_policy::UnorderedSet:
      return "unordered_set";
    case Column_policy::Vector:
      return "vector";
    case Column_policy::IntrusiveSet:
      return "intrusive_set";
  }
  throw std::invalid_argument("Unsupported column policy.");
}

}  // namespace multipers::persistence_provider
#endif
