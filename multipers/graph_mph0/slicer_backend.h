#pragma once

#include <memory>

#include <gudhi/Multi_persistence/Persistence_backend.h>

namespace multipers::graph_mph0 {

// Independently compiled graph persistence; the worker retains its immutable
// chain snapshot. This declaration carries neither grades nor reducer templates.
std::unique_ptr<Gudhi::multi_persistence::Persistence_backend> make_graph_persistence_backend(
    const Gudhi::multi_persistence::Backend_options& options);

}  // namespace multipers::graph_mph0
