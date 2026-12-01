// The one runtime persistence-backend resolver of Multipers, compiled into libmultipers_core.
//
// Backend options are resolved to a typed factory once, at construction or deserialization; workers then call only
// that factory. All bundled Matrix and cohomology variants are instantiated here, and nowhere else in Multipers.
#include "Persistence_provider_interface.h"

#include <stdexcept>

#include <gudhi/Multi_persistence/Persistence_backend_matrix.h>
#include <gudhi/Multi_persistence/Persistence_backend_vineyard.h>
#include <gudhi/Multi_persistence/Persistence_interface_cohomology.h>

namespace multipers::persistence_provider {

namespace {

using Gudhi::multi_persistence::make_cohomology_persistence_backend;
using Gudhi::multi_persistence::make_matrix_persistence_backend;
using Gudhi::multi_persistence::make_vineyard_persistence_backend;

template <Column_policy Column>
Backend_factory matrix_factory(const Backend_options& options) {
  if (options.vineyard) {
    switch (options.matrix) {
      case Matrix_form::RU:
        return make_vineyard_persistence_backend<Column, Matrix_form::RU>;
      case Matrix_form::Chain:
        return make_vineyard_persistence_backend<Column, Matrix_form::Chain>;
      case Matrix_form::R:
        throw std::invalid_argument("The R matrix does not support vineyard updates; select RU or Chain.");
    }
  } else {
    switch (options.matrix) {
      case Matrix_form::R:
        return make_matrix_persistence_backend<Column, Matrix_form::R>;
      case Matrix_form::RU:
        return make_matrix_persistence_backend<Column, Matrix_form::RU>;
      case Matrix_form::Chain:
        return make_matrix_persistence_backend<Column, Matrix_form::Chain>;
    }
  }
  throw std::invalid_argument("Unknown persistence matrix form.");
}

}  // namespace

Backend_factory backend_factory(const Backend_options& options) {
  switch (options.kind) {
    case Backend_kind::Graph:
      return multipers::graph_mph0::make_graph_persistence_backend;
    case Backend_kind::Cohomology:
      // The cohomology provider ignores the matrix form and column policy.
      if (options.vineyard) throw std::invalid_argument("The cohomology backend does not support vineyard updates.");
      return make_cohomology_persistence_backend;
    case Backend_kind::Matrix:
      if (options.vineyard && options.matrix == Matrix_form::R)
        throw std::invalid_argument("The R matrix does not support vineyard updates; select RU or Chain.");
      switch (options.column) {
        case Column_policy::UnorderedSet:
          return matrix_factory<Column_policy::UnorderedSet>(options);
        case Column_policy::Vector:
          return matrix_factory<Column_policy::Vector>(options);
        case Column_policy::IntrusiveSet:
          return matrix_factory<Column_policy::IntrusiveSet>(options);
      }
      throw std::invalid_argument("Unknown persistence column policy.");
  }
  throw std::invalid_argument("Unknown persistence backend kind.");
}

}  // namespace multipers::persistence_provider
