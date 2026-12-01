#include "slicer_backend.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <gudhi/Multi_persistence/Persistence_backend_detail.h>
#include <gudhi/persistence_interval.h>

#include "link_cut_forest.h"

namespace multipers::graph_mph0 {

using Gudhi::multi_persistence::Backend_kind;
using Gudhi::multi_persistence::Backend_options;
using Gudhi::multi_persistence::Cell_id;
using Gudhi::multi_persistence::Chain_dimension;
using Gudhi::multi_persistence::Column_policy;
using Gudhi::multi_persistence::Endpoint_pair;
using Gudhi::multi_persistence::Persistence_backend;
using Gudhi::multi_persistence::Prepared_order_view;
using Gudhi::multi_persistence::Topology_view;

// One graph algorithm owns the compact active topology and all dynamic state.
// Its only borrowed view is the worker-owned immutable source snapshot.
class Graph_persistence_backend final : public Gudhi::multi_persistence::detail::Backend_state {
 public:
  using Dimension = Chain_dimension;
  using Index = Cell_id;
  using Bar = Gudhi::persistence_matrix::Persistence_interval<Dimension, Index>;

  explicit Graph_persistence_backend(bool vineyard) : vineyard_(vineyard) {}

  Graph_persistence_backend(const Graph_persistence_backend&) = default;
  Graph_persistence_backend(Graph_persistence_backend&&) noexcept = default;
  Graph_persistence_backend& operator=(Graph_persistence_backend&&) noexcept = default;

  std::unique_ptr<Persistence_backend> clone() const override {
    // Link-cut nodes/edges contain vector indices, not pointers into another backend.
    return std::make_unique<Graph_persistence_backend>(*this);
  }

  bool has_representatives() const noexcept override { return false; }

  // Historical Graph scalar initialization/update ignores ignore_infinite for
  // both vineyard modes, but empty lifetimes are always absent. Active scalar
  // queries additionally exclude +infinity through reduce_values explicitly.
  void initialize(Topology_view topology,
                  std::span<const double> arrivals,
                  [[maybe_unused]] bool ignore_infinite,
                  std::span<const std::uint8_t> present = {}) override {
    validate_graph_topology(topology);
    validate_arrivals(topology, arrivals, false, present);
    Graph_persistence_backend replacement(vineyard_);
    std::size_t count = 0;
    for (std::size_t cell = 0; cell < topology.size(); ++cell) count += cell_present(present, cell);
    replacement.active_.reserve(count);
    for (std::size_t cell = 0; cell < topology.size(); ++cell)
      if (cell_present(present, cell)) replacement.active_.push_back(static_cast<Cell_id>(cell));
    replacement.prepare_active(topology);
    replacement.update_graph(Scalar_values{arrivals, replacement.active_});
    replacement.finish_update();
    *this = std::move(replacement);
  }

  void update(std::span<const double> arrivals,
              [[maybe_unused]] bool ignore_infinite,
              std::span<const std::uint8_t> present = {}) override {
    require_initialized();
    validate_arrivals(topology_, arrivals, false, present);
    bool same_basis = true;
    for (std::size_t cell = 0; cell < topology_.size(); ++cell)
      if (cell_present(present, cell) != (active_inverse_[cell] != Gudhi::multi_persistence::detail::missing_cell)) {
        same_basis = false;
        break;
      }
    if (!same_basis) {
      if (vineyard_)
        throw std::invalid_argument(
            "Scalar Graph vineyard updates require the initialized present basis; initialize a new lifecycle.");
      initialize(topology_, arrivals, false, present);
      return;
    }
    update_graph(Scalar_values{arrivals, active_});
    finish_update();
  }

  void reduce(Topology_view topology, Prepared_order_view prepared) override {
    if (!initialized_ || !same_topology(topology_, topology)) validate_graph_topology(topology);
    validate_prepared(topology, prepared);
    if (initialized_) {
      bool same_basis = same_snapshot_and_size(topology, prepared.cell_ids.size());
      if (same_basis)
        for (Cell_id cell : active_)
          if (inverse_[cell] == Gudhi::multi_persistence::detail::missing_cell) {
            same_basis = false;
            break;
          }
      if (vineyard_ && !same_basis)
        throw std::invalid_argument(
            "Graph vineyard updates require the same snapshot and active basis; initialize a new lifecycle.");
      if (same_basis) {
        update_graph(Prepared_values{inverse_, active_});
        finish_update();
        return;
      }
    }
    Graph_persistence_backend replacement(vineyard_);
    replacement.active_.assign(prepared.cell_ids.begin(), prepared.cell_ids.end());
    std::sort(replacement.active_.begin(), replacement.active_.end());
    replacement.inverse_ = std::move(inverse_);
    replacement.prepare_active(topology);
    replacement.update_graph(Prepared_values{replacement.inverse_, replacement.active_});
    replacement.finish_update();
    *this = std::move(replacement);
  }

  void reduce_values(Topology_view topology, std::span<const double> arrivals) override {
    if (!initialized_ || !same_topology(topology_, topology)) validate_graph_topology(topology);
    validate_arrivals(topology, arrivals, true);
    std::size_t active_count = 0;
    for (double arrival : arrivals)
      if (arrival != std::numeric_limits<double>::infinity()) ++active_count;
    if (initialized_) {
      bool same_basis = same_snapshot_and_size(topology, active_count);
      if (same_basis)
        for (Cell_id cell : active_)
          if (arrivals[cell] == std::numeric_limits<double>::infinity()) {
            same_basis = false;
            break;
          }
      if (vineyard_ && !same_basis)
        throw std::invalid_argument(
            "Graph vineyard updates require the same snapshot and active basis; initialize a new lifecycle.");
      if (same_basis) {
        // Actual scalar comparisons preserve equal-arrival vine order; this
        // direct query path never substitutes canonical prepared ranks.
        update_graph(Scalar_values{arrivals, active_});
        finish_update();
        return;
      }
    }
    Graph_persistence_backend replacement(vineyard_);
    replacement.active_.reserve(active_count);
    for (std::size_t cell = 0; cell < topology.size(); ++cell)
      if (arrivals[cell] != std::numeric_limits<double>::infinity())
        replacement.active_.push_back(static_cast<Cell_id>(cell));
    replacement.prepare_active(topology);
    replacement.update_graph(Scalar_values{arrivals, replacement.active_});
    replacement.finish_update();
    *this = std::move(replacement);
  }

  const std::vector<Endpoint_pair>& pairs() override {
    require_initialized();
    if (pairs_valid_) return pair_cache_;
    pair_cache_.reserve(bars_.size());
    std::uint64_t slot = 0;
    for (const Bar& bar : bars_) {
      const bool essential = bar.death == Bar::inf;
      pair_cache_.push_back({active_[bar.birth],
                             essential ? Gudhi::multi_persistence::detail::missing_cell : active_[bar.death],
                             essential,
                             bar.dim,
                             slot++});
    }
    if (!vineyard_) {
      std::sort(pair_cache_.begin(), pair_cache_.end(), [&](const Endpoint_pair& a, const Endpoint_pair& b) {
        return graph_order_position_[active_inverse_[a.birth]] < graph_order_position_[active_inverse_[b.birth]];
      });
      for (std::size_t i = 0; i < pair_cache_.size(); ++i) pair_cache_[i].bar_id = i;
    }
    pairs_valid_ = true;
    return pair_cache_;
  }

  std::vector<Cell_id> representative_cycle(std::uint64_t, bool) override {
    throw std::logic_error("Graph backend does not provide representative cycles");
  }

  std::vector<std::vector<Cell_id>> representative_cycles(bool,
                                                          std::optional<Chain_dimension> = std::nullopt) override {
    throw std::logic_error("Graph backend does not provide representative cycles");
  }

 private:
  struct Scalar_values {
    std::span<const double> arrivals;
    std::span<const Cell_id> active;

    double operator[](Index local) const { return arrivals[active[local]]; }
  };

  struct Prepared_values {
    std::span<const Cell_id> ranks;
    std::span<const Cell_id> active;

    Cell_id operator[](Index local) const { return ranks[active[local]]; }
  };

  static void validate_graph_topology(Topology_view topology) {
    validate_topology(topology);
    if (topology.size() == 0) return;
    const Dimension base = *std::min_element(topology.dimensions.begin(), topology.dimensions.end());
    for (std::size_t generator = 0; generator < topology.size(); ++generator) {
      const auto boundary = topology.boundary(static_cast<Cell_id>(generator));
      if (topology.dimensions[generator] == base) {
        if (!boundary.empty()) throw std::invalid_argument("Graph vertex boundary must be empty");
        continue;
      }
      // Wide arithmetic admits INT_MAX vertex-only input without overflow.
      if (static_cast<std::int64_t>(topology.dimensions[generator]) != static_cast<std::int64_t>(base) + 1)
        throw std::invalid_argument("Graph backend requires two adjacent generator dimensions");
      if (boundary.empty()) continue;
      if (boundary.size() != 2)
        throw std::invalid_argument("Graph nonempty relation boundary must contain exactly two generators");
      if (boundary[0] == boundary[1]) throw std::invalid_argument("Graph relation endpoints must be distinct");
      for (Cell_id vertex : boundary)
        if (vertex >= generator || topology.dimensions[vertex] != base)
          throw std::invalid_argument("Graph edge endpoint is invalid");
    }
  }

  bool same_snapshot_and_size(Topology_view topology, std::size_t active_count) const {
    return same_topology(topology_, topology) && active_count == active_.size();
  }

  void prepare_active(Topology_view topology) {
    topology_ = topology;
    base_degree_ = topology.size() == 0 ? 0 : *std::min_element(topology.dimensions.begin(), topology.dimensions.end());
    active_inverse_.assign(topology.size(), Gudhi::multi_persistence::detail::missing_cell);
    dimensions_.resize(active_.size());
    boundaries_.resize(active_.size());
    for (std::size_t local = 0; local < active_.size(); ++local) {
      active_inverse_[active_[local]] = static_cast<Cell_id>(local);
      dimensions_[local] = topology.dimensions[active_[local]];
    }
    for (std::size_t local = 0; local < active_.size(); ++local) {
      const auto boundary = topology.boundary(active_[local]);
      if (!boundary.empty())
        boundaries_[local].endpoints = {active_inverse_[boundary[0]], active_inverse_[boundary[1]]};
    }
  }

  template <class Values>
  void update_graph(const Values& values) {
    if (!vineyard_) graph_initialized_ = false;
    if (!graph_initialized_) {
      graph_order_.resize(dimensions_.size());
      std::iota(graph_order_.begin(), graph_order_.end(), 0);
      std::sort(graph_order_.begin(), graph_order_.end(), [&](Index a, Index b) {
        if (dimensions_[a] != dimensions_[b]) return dimensions_[a] < dimensions_[b];
        if (values[a] < values[b]) return true;
        if (values[b] < values[a]) return false;
        return a < b;
      });
      bars_ = compute_bars();
      std::sort(bars_.begin(), bars_.end(), bar_less);
      if (vineyard_) initialize_vineyard_state();
      graph_initialized_ = true;
      return;
    }
    // Match Matrix vineyard: strict adjacent swaps within dimension blocks.
    for (Index i = 1; i < graph_order_.size(); ++i) {
      Index current = i;
      while (current > 0 && dimensions_[graph_order_[current]] == dimensions_[graph_order_[current - 1]] &&
             values[graph_order_[current]] < values[graph_order_[current - 1]]) {
        vine_swap(current - 1);
        --current;
      }
    }
  }

  void finish_update() {
    order_.resize(graph_order_.size());
    if (!vineyard_) graph_order_position_.resize(graph_order_.size());
    for (std::size_t rank = 0; rank < graph_order_.size(); ++rank) {
      const Cell_id local = graph_order_[rank];
      order_[rank] = active_[local];
      if (!vineyard_) graph_order_position_[local] = static_cast<Cell_id>(rank);
    }
    initialized_ = true;
    invalidate_results();
  }

  bool vineyard_;
  std::vector<Cell_id> active_;
  std::vector<Cell_id> active_inverse_;
  static constexpr std::size_t no_slot = std::numeric_limits<std::size_t>::max();

  struct Boundary {
    static constexpr Index empty_endpoint = std::numeric_limits<Index>::max();

    std::array<Index, 2> endpoints = {empty_endpoint, empty_endpoint};

    [[nodiscard]] bool empty() const { return endpoints[0] == empty_endpoint; }

    [[nodiscard]] const Index& operator[](std::size_t index) const { return endpoints[index]; }

    [[nodiscard]] auto begin() const { return endpoints.begin(); }

    [[nodiscard]] auto end() const { return empty() ? endpoints.begin() : endpoints.end(); }
  };

  static bool bar_less(const Bar& a, const Bar& b) {
    return std::tie(a.dim, a.birth, a.death) < std::tie(b.dim, b.birth, b.death);
  }

  std::vector<Bar> compute_bars() const {
    std::vector<Bar> bars;
    const Index count = dimensions_.size();
    std::vector<Index> vertex_number(count, count);
    std::vector<Index> graph_order_position(count);
    Index number_of_vertices = 0;
    for (Index position = 0; position < count; ++position) {
      const Index generator = graph_order_[position];
      graph_order_position[generator] = position;
      if (dimensions_[generator] == base_degree_) vertex_number[generator] = number_of_vertices++;
    }

    std::vector<Index> parent(number_of_vertices);
    std::vector<Index> component_birth(number_of_vertices, count);
    std::iota(parent.begin(), parent.end(), 0);
    for (Index generator = 0; generator < count; ++generator) {
      if (dimensions_[generator] == base_degree_) component_birth[vertex_number[generator]] = generator;
    }
    auto root = [&](Index vertex) {
      Index current = vertex;
      while (parent[current] != current) current = parent[current];
      while (parent[vertex] != vertex) {
        const Index next = parent[vertex];
        parent[vertex] = current;
        vertex = next;
      }
      return current;
    };

    for (Index generator : graph_order_) {
      if (dimensions_[generator] == base_degree_) continue;

      if (boundaries_[generator].empty()) {
        bars.emplace_back(generator, Bar::inf, base_degree_ + 1);
        continue;
      }
      const Index u = vertex_number[boundaries_[generator][0]];
      const Index v = vertex_number[boundaries_[generator][1]];
      Index ru = root(u);
      Index rv = root(v);
      if (ru == rv) {
        bars.emplace_back(generator, Bar::inf, base_degree_ + 1);
        continue;
      }

      if (graph_order_position[component_birth[rv]] < graph_order_position[component_birth[ru]]) std::swap(ru, rv);
      bars.emplace_back(component_birth[rv], generator, base_degree_);
      parent[rv] = ru;
    }

    for (Index vertex = 0; vertex < number_of_vertices; ++vertex) {
      if (root(vertex) == vertex) bars.emplace_back(component_birth[vertex], Bar::inf, base_degree_);
    }
    return bars;
  }

  void initialize_vineyard_state() {
    constexpr std::size_t no_slot = Graph_persistence_backend::no_slot;
    const Index count = dimensions_.size();
    graph_order_position_.resize(count);
    vertex_number_.assign(count, count);
    positive_edges_.assign(count, false);
    death_by_birth_.assign(count, Bar::inf);
    birth_by_death_.assign(count, Bar::inf);
    h0_slot_by_birth_.assign(count, no_slot);
    h1_slot_by_edge_.assign(count, no_slot);

    number_of_vertices_ = 0;
    for (Index position = 0; position < count; ++position) {
      const Index generator = graph_order_[position];
      graph_order_position_[generator] = position;
      if (dimensions_[generator] == base_degree_) vertex_number_[generator] = number_of_vertices_++;
    }

    for (std::size_t slot = 0; slot < bars_.size(); ++slot) {
      const Bar& bar = bars_[slot];
      if (bar.dim == base_degree_) {
        death_by_birth_[bar.birth] = bar.death;
        if (bar.death != Bar::inf) birth_by_death_[bar.death] = bar.birth;
        h0_slot_by_birth_[bar.birth] = slot;
      } else {
        positive_edges_[bar.birth] = true;
        h1_slot_by_edge_[bar.birth] = slot;
      }
    }

    tree_forest_.reset(number_of_vertices_);
    for (Index generator = 0; generator < count; ++generator) {
      if (dimensions_[generator] != base_degree_ && !boundaries_[generator].empty() && !positive_edges_[generator]) {
        tree_forest_.link(generator,
                          vertex_number_[boundaries_[generator][0]],
                          vertex_number_[boundaries_[generator][1]],
                          graph_order_position_[generator]);
      }
    }

    // The graph's connected components do not depend on filtration order.
    // Cache them once so dynamic-tree path queries can skip connectivity work.
    component_id_.resize(number_of_vertices_);
    std::iota(component_id_.begin(), component_id_.end(), 0);
    auto component_root = [&](Index vertex) {
      while (component_id_[vertex] != vertex) {
        component_id_[vertex] = component_id_[component_id_[vertex]];
        vertex = component_id_[vertex];
      }
      return vertex;
    };
    for (Index generator = 0; generator < count; ++generator) {
      if (dimensions_[generator] == base_degree_ || boundaries_[generator].empty()) continue;
      const Index first = component_root(vertex_number_[boundaries_[generator][0]]);
      const Index second = component_root(vertex_number_[boundaries_[generator][1]]);
      if (first != second) component_id_[second] = first;
    }
    for (Index vertex = 0; vertex < number_of_vertices_; ++vertex) {
      component_id_[vertex] = component_root(vertex);
    }
  }

  [[nodiscard]] bool is_tree_edge(Index edge) const { return !boundaries_[edge].empty() && !positive_edges_[edge]; }

  void swap_order(Index position, Index first, Index second) {
    std::swap(graph_order_[position], graph_order_[position + 1]);
    graph_order_position_[first] = position + 1;
    graph_order_position_[second] = position;
  }

  std::optional<typename Link_cut_forest<Index>::Edge> path_bottleneck(Index first_vertex, Index second_vertex) {
    const Index first = vertex_number_[first_vertex];
    const Index second = vertex_number_[second_vertex];
    if (first == second || component_id_[first] != component_id_[second]) return std::nullopt;
    return tree_forest_.path_bottleneck_trusted(first, second);
  }

  void swap_vertices(Index position, Index first, Index second) {
    const auto merge = path_bottleneck(first, second);
    const Index first_death = death_by_birth_[first];
    const Index second_death = death_by_birth_[second];
    const bool exchange = merge && second_death == merge->id &&
                          (first_death == Bar::inf || graph_order_position_[first_death] > merge->weight);
    if (exchange) {
      const std::size_t first_slot = h0_slot_by_birth_[first];
      const std::size_t second_slot = h0_slot_by_birth_[second];
      if (first_slot == no_slot || second_slot == no_slot) {
        throw std::logic_error("Missing Graph vineyard H0 slot");
      }

      death_by_birth_[first] = second_death;
      death_by_birth_[second] = first_death;
      birth_by_death_[second_death] = first;
      if (first_death != Bar::inf) birth_by_death_[first_death] = second;
      bars_[first_slot] = Bar(second, first_death, base_degree_);
      bars_[second_slot] = Bar(first, second_death, base_degree_);
      std::swap(h0_slot_by_birth_[first], h0_slot_by_birth_[second]);
    }
    swap_order(position, first, second);
  }

  bool path_reaches_before(Index source, Index target, Index edge_position) {
    if (source == target) return true;
    const auto maximum = path_bottleneck(source, target);
    return maximum && maximum->weight < edge_position;
  }

  void swap_tree_edges(Index position, Index first, Index second) {
    const Index first_birth = birth_by_death_[first];
    const Index second_birth = birth_by_death_[second];
    if (first_birth == Bar::inf || second_birth == Bar::inf) {
      throw std::logic_error("Missing Graph vineyard H0 death inverse");
    }

    bool attaches_to_first_birth = false;
    for (Index endpoint : boundaries_[second]) {
      if (path_reaches_before(first_birth, endpoint, position)) {
        attaches_to_first_birth = true;
        break;
      }
    }
    bool exchange = false;
    if (attaches_to_first_birth) {
      const auto merge = path_bottleneck(first_birth, second_birth);
      if (!merge) throw std::logic_error("Graph vineyard tree births are disconnected");
      exchange = merge->id == first ||
                 (merge->id == second && graph_order_position_[first_birth] > graph_order_position_[second_birth]);
    }

    if (exchange) {
      death_by_birth_[first_birth] = second;
      death_by_birth_[second_birth] = first;
      birth_by_death_[first] = second_birth;
      birth_by_death_[second] = first_birth;
      bars_[h0_slot_by_birth_[first_birth]] = Bar(first_birth, second, base_degree_);
      bars_[h0_slot_by_birth_[second_birth]] = Bar(second_birth, first, base_degree_);
    }
    tree_forest_.update_weight_trusted(first, position + 1);
    tree_forest_.update_weight_trusted(second, position);
    swap_order(position, first, second);
  }

  bool positive_path_uses_tree_edge(Index positive_edge, Index tree_edge) {
    const auto maximum = path_bottleneck(boundaries_[positive_edge][0], boundaries_[positive_edge][1]);
    return maximum && maximum->id == tree_edge;
  }

  void exchange_tree_and_positive(Index position, Index tree_edge, Index positive_edge) {
    const Index birth = birth_by_death_[tree_edge];
    const std::size_t h0_slot = birth == Bar::inf ? no_slot : h0_slot_by_birth_[birth];
    const std::size_t h1_slot = h1_slot_by_edge_[positive_edge];
    if (h0_slot == no_slot) {
      throw std::logic_error("Missing Graph vineyard H0 slot");
    }
    if (h1_slot == no_slot) {
      throw std::logic_error("Missing Graph vineyard H1 slot");
    }

    // The immediately preceding positive-path query proved this active edge
    // lies on the chord's path. Cutting it disconnects the chord's endpoints.
    tree_forest_.cut_active_trusted(tree_edge);
    try {
      tree_forest_.link_disconnected_trusted(positive_edge,
                                             vertex_number_[boundaries_[positive_edge][0]],
                                             vertex_number_[boundaries_[positive_edge][1]],
                                             position);
    } catch (...) {
      tree_forest_.link_disconnected_trusted(
          tree_edge, vertex_number_[boundaries_[tree_edge][0]], vertex_number_[boundaries_[tree_edge][1]], position);
      throw;
    }

    death_by_birth_[birth] = positive_edge;
    birth_by_death_[tree_edge] = Bar::inf;
    birth_by_death_[positive_edge] = birth;
    bars_[h0_slot] = Bar(birth, positive_edge, base_degree_);

    positive_edges_[tree_edge] = true;
    positive_edges_[positive_edge] = false;
    h1_slot_by_edge_[positive_edge] = no_slot;
    h1_slot_by_edge_[tree_edge] = h1_slot;
    bars_[h1_slot] = Bar(tree_edge, Bar::inf, base_degree_ + 1);
    swap_order(position, tree_edge, positive_edge);
  }

  void swap_edges(Index position, Index first, Index second) {
    const bool first_tree = is_tree_edge(first);
    const bool second_tree = is_tree_edge(second);
    if (first_tree && second_tree) {
      swap_tree_edges(position, first, second);
      return;
    }
    if (first_tree && !boundaries_[second].empty() && positive_path_uses_tree_edge(second, first)) {
      exchange_tree_and_positive(position, first, second);
      return;
    }

    // The persistence pairing is unchanged. Keep the dynamic forest's edge
    // ranks synchronized with the new filtration order.
    if (first_tree) tree_forest_.update_weight_trusted(first, position + 1);
    if (second_tree) tree_forest_.update_weight_trusted(second, position);
    swap_order(position, first, second);
  }

  void vine_swap(Index position) {
    const Index first = graph_order_[position];
    const Index second = graph_order_[position + 1];
    if (dimensions_[first] == base_degree_) {
      swap_vertices(position, first, second);
    } else {
      swap_edges(position, first, second);
    }
  }

  std::vector<Dimension> dimensions_;
  std::vector<Boundary> boundaries_;
  std::vector<Index> graph_order_;
  std::vector<Index> graph_order_position_;
  std::vector<Index> vertex_number_;
  std::vector<Index> component_id_;
  std::vector<Index> death_by_birth_;
  std::vector<Index> birth_by_death_;
  std::vector<Bar> bars_;
  std::vector<bool> positive_edges_;
  std::vector<std::size_t> h0_slot_by_birth_;
  std::vector<std::size_t> h1_slot_by_edge_;
  Link_cut_forest<Index> tree_forest_;
  Index number_of_vertices_ = 0;
  Dimension base_degree_ = 0;
  bool graph_initialized_ = false;
};

std::unique_ptr<Persistence_backend> make_graph_persistence_backend(const Backend_options& options) {
  if (options.kind != Backend_kind::Graph)
    throw std::invalid_argument("The Graph factory requires Graph backend options.");
  if (options.column != Column_policy::UnorderedSet)
    throw std::invalid_argument("Graph persistence supports only the UnorderedSet column policy.");
  return std::make_unique<Graph_persistence_backend>(options.vineyard);
}

}  // namespace multipers::graph_mph0
