#pragma once

#include <memory>

#include <gudhi/Multi_persistence/Persistence_backend.h>

namespace multipers::graph_mph0 {

// Independently compiled graph persistence; the worker retains its immutable
// chain snapshot. These declarations carry neither grades nor reducer templates.
// Both factories create the same algorithm, without and with vineyard updates.
std::unique_ptr<Gudhi::multi_persistence::Persistence_backend> make_graph_persistence_backend();
std::unique_ptr<Gudhi::multi_persistence::Persistence_backend> make_graph_vineyard_persistence_backend();

}  // namespace multipers::graph_mph0
