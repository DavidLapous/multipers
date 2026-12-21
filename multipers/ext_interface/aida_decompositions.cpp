// Generates AIDA's decompositions of GF(2)^k, 2 <= k <= 8, on first use. Each extension linking
// this file keeps its own tables.
#include <aida_functions.hpp>
#include <grlina/matrices/dense.hpp>
#include <grlina/subspaces.hpp>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace aida {

namespace {

constexpr std::array<std::size_t, max_generated_decomposition_dim - 1> counts{2, 7, 43, 186, 1954, 14605, 297181};

// One pass over AIDA's reduced cover: the pivot sets in increasing subspace rank, then the fillings of
// each reduced first subspace beside the coordinate complement of its pivots. With each basis vector
// at the index of its pivot or coordinate, the basis is I + A, where A sends pivots to later
// non-pivots. So A^2 = 0, I + A is its own inverse, and the change from the previous basis I + L is
// (I + L)(I + A) = I + L + A: L A = 0 as the pivots are the same, or as A = 0 for new pivots.
vec<transition> generate(std::size_t k) {
  vec<transition> transitions;
  transitions.reserve(counts[k - 2]);
  vec<bitset> columns(k);
  std::array<unsigned, max_generated_decomposition_dim> last{};  // the columns of L
  const int dimension = static_cast<int>(k);
  vec<bitset> pivot_sets;
  for (int rank = 1; rank <= (dimension - 1) / 2; ++rank) {
    const auto group = generateAllBitsetsWithKOnes(dimension, rank);
    pivot_sets.insert(pivot_sets.end(), group.begin(), group.end());
  }
  if (k % 2 == 0) {
    const auto half = generateHalfBitsets(dimension);
    pivot_sets.insert(pivot_sets.end(), half.begin(), half.end());
  }
  for (const auto& pivots : pivot_sets) {
    const auto positions = getEchelonPositions(pivots);
    std::array<std::size_t, max_generated_decomposition_dim / 2> pivot_rows{};
    std::size_t rank = 0;
    for (auto row = pivots.find_first(); row != pivots.npos; row = pivots.find_next(row)) pivot_rows[rank++] = row;
    std::array<unsigned, max_generated_decomposition_dim> next{};  // the columns of A
    const std::size_t fillings = std::size_t{1} << positions.size();
    for (std::size_t filling = 0; filling < fillings; ++filling) {
      // Counting up to filling flips its lowest set bit and the bits below: under two on average.
      std::size_t flipped = filling == 0 ? 0 : filling ^ (filling - 1);
      for (std::size_t i = 0; flipped != 0; ++i, flipped >>= 1)
        next[pivot_rows[positions[i].first]] ^= 1u << positions[i].second;
      for (std::size_t j = 0; j < k; ++j) columns[j] = bitset(k, (1u << j) ^ last[j] ^ next[j]);
      transitions.emplace_back(columns, pivots);
      last = next;
    }
  }
  return transitions;
}

template <std::size_t k>
const vec<transition>& table() {
  // Never destroyed: other threads may still read it while the process exits.
  static const auto* const transitions = new vec<transition>(generate(k));
  return *transitions;
}

}  // namespace

const vec<transition>& generated_vector_space_decompositions(std::size_t k) {
  static_assert(max_generated_decomposition_dim == 8);
  switch (k) {
    case 2: return table<2>();
    case 3: return table<3>();
    case 4: return table<4>();
    case 5: return table<5>();
    case 6: return table<6>();
    case 7: return table<7>();
    case 8: return table<8>();
    default: throw std::invalid_argument("No generated AIDA decompositions of GF(2)^" + std::to_string(k));
  }
}

}  // namespace aida
