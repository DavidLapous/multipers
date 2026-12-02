// Exact invariant checks and end-to-end timings on the pinned query implementation.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#ifdef GUDHI_USE_TBB
#include <oneapi/tbb/global_control.h>
#endif

#include <gudhi/Multi_filtration/Flat_array_filtration.h>
#include <gudhi/Multi_parameter_filtration_value.h>
#include <gudhi/Multi_persistence/Persistence_backend_vineyard.h>
#include <gudhi/Multi_persistence/Persistence_interface_cohomology.h>
#include <gudhi/hilbert_signed_measure.h>
#include <gudhi/rank_invariant.h>

namespace mp = Gudhi::multi_persistence;
namespace detail = mp::detail;
using Fil = Gudhi::multi_filtration::Multi_parameter_filtration_value<
    Gudhi::multi_filtration::Flat_array_filtration<double>>;
using Measure = std::map<std::vector<int>, int>;
using Bar = std::tuple<std::size_t, double, double>;
using Barcodes = std::vector<std::vector<Bar>>;
constexpr auto column = Gudhi::persistence_matrix::Column_types::UNORDERED_SET;
constexpr auto vine_factory = mp::make_vineyard_persistence_backend<column, mp::Matrix_form::RU>;
constexpr auto matrix_factory = mp::make_matrix_persistence_backend<column, mp::Matrix_form::RU>;
constexpr std::array<mp::Backend_factory, 3> factories{
    vine_factory, matrix_factory, mp::make_cohomology_persistence_backend};
constexpr std::array<const char*, 3> backend_names{"vineyard", "matrix", "cohomology"};

void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

template <class SM>
Measure canonical(const SM& sm) {
  Measure result;
  const auto width = sm.numberOfParameters;
  require(sm.coordinates.size() == sm.values.size() * width, "Malformed signed measure");
  for (std::size_t i = 0; i < sm.values.size(); ++i) {
    std::vector<int> point(sm.coordinates.begin() + i * width, sm.coordinates.begin() + (i + 1) * width);
    result[point] += sm.values[i];
  }
  for (auto it = result.begin(); it != result.end();) {
    if (it->second == 0) it = result.erase(it);
    else ++it;
  }
  return result;
}

auto query(const mp::Slicer& slicer, const std::vector<int>& shape, const std::vector<int>& degrees,
           bool rank, int jobs, bool pad = false, bool ignore_inf = true) {
  if (rank) return mp::compute_sparse_rank_signed_measure<int, int>(slicer, shape, degrees, pad, ignore_inf, jobs);
  return mp::compute_sparse_hilbert_signed_measure<int, int>(slicer, shape, degrees, pad, ignore_inf, false, jobs);
}

// Fixed-seed flag 2-complex with grades dominating every face. Construction is
// outside timing. Two compatible corners optionally exercise multi-criticality.
mp::Multi_parameter_filtered_complex make_complex(int vertices, int dimension, int parameters,
                                                  int extent, bool multi = false) {
  std::mt19937 rng(42);
  std::vector<std::vector<mp::Cell_id>> boundaries(vertices);
  std::vector<mp::Chain_dimension> dimensions(vertices, 0);
  std::vector<std::vector<double>> grades(vertices, std::vector<double>(parameters));
  for (auto& row : grades)
    for (auto& grade : row) grade = rng() % std::max(1, extent / 2);
  std::vector<std::vector<int>> edges(vertices, std::vector<int>(vertices, -1));
  auto add_cell = [&](std::vector<mp::Cell_id> boundary, int dim) {
    std::vector<double> grade(parameters, 0);
    for (int p = 0; p < parameters; ++p) {
      for (auto face : boundary) grade[p] = std::max(grade[p], grades[face][p]);
      grade[p] = std::min<double>(extent - 1, grade[p] + rng() % std::max(1, extent / 3));
    }
    const int index = static_cast<int>(boundaries.size());
    boundaries.push_back(std::move(boundary));
    dimensions.push_back(dim);
    grades.push_back(std::move(grade));
    return index;
  };
  for (int i = 0; i < vertices; ++i)
    for (int j = i + 1; j < vertices; ++j)
      if (rng() % 100 < 18) edges[i][j] = add_cell({mp::Cell_id(i), mp::Cell_id(j)}, 1);
  if (dimension >= 2)
    for (int i = 0; i < vertices; ++i)
      for (int j = i + 1; j < vertices; ++j)
        for (int k = j + 1; k < vertices; ++k)
          if (edges[i][j] >= 0 && edges[i][k] >= 0 && edges[j][k] >= 0)
            add_cell({mp::Cell_id(edges[i][j]), mp::Cell_id(edges[i][k]), mp::Cell_id(edges[j][k])}, 2);
  std::vector<Fil> values;
  for (auto row : grades) {
    if (multi) {
      const auto first = row;
      for (int p = 0; p < parameters; ++p) row.push_back(first[p] + (p % 2 ? -1 : 1));
    }
    values.emplace_back(row.begin(), row.end(), parameters);
  }
  return mp::complex_from_filtration_values<Fil>(boundaries, dimensions, values);
}

// Both original and patched Slice_sweep retain an exact output index while
// forwarding all geometry and enumeration to the real path family.
template <class Family>
struct Numbered_family {
  struct Path { typename Family::Path inner; std::size_t index; };
  Family family;
  std::size_t path_count() const { return family.path_count(); }
  Path path_from_index(std::size_t i) const { return {family.path_from_index(i), i}; }
  void next_path(Path& p) const { family.next_path(p.inner); ++p.index; }
  template <class Value>
  auto slice_value(const Value& v, const Path& p) const { return family.slice_value(v, p.inner); }
};

template <class Family>
Barcodes barcodes(const mp::Slicer& slicer, const Family& family, int jobs) {
  Barcodes result(family.path_count());
  const std::vector<int> degrees{0, 1, 2};
  const detail::Slice_sweep sweep(slicer, Numbered_family<Family>{family}, degrees, true, jobs);
  sweep.for_each_path([&](auto& worker, const auto& path) {
    sweep.for_each_bar(worker, path, [&](std::size_t degree, double birth, double death) {
      if (birth < death) result[path.index].emplace_back(degree, birth, death);
    });
  });
  for (auto& path : result) std::sort(path.begin(), path.end());
  return result;
}

template <class Family>
void verify_barcodes(const mp::Slicer& vine, const Family& family) {
  const auto expected = barcodes(vine, family, 1);
  for (int jobs : {2, 3, 0, -1}) {
    require(barcodes(vine, family, jobs) == expected, "Parallel vineyard changed path endpoints");
    for (auto factory : {matrix_factory, mp::make_cohomology_persistence_backend}) {
      const mp::Slicer independent(vine.get_filtered_complex(), factory);
      require(barcodes(independent, family, jobs) == expected, "Independent backend changed path endpoints");
    }
  }
}

// Force all blocks onto one physical thread: a per-thread vineyard state would
// incorrectly initialize only once, rather than once for each contiguous block.
void verify_block_lifetimes() {
#ifdef GUDHI_USE_TBB
  tbb::global_control single_thread(tbb::global_control::max_allowed_parallelism, 1);
#endif
  const mp::Slicer source(make_complex(10, 1, 2, 4), vine_factory);
  struct Counting_slicer {
    const mp::Slicer& source;
    mutable std::atomic<int> fresh_count{0};
    const auto& get_filtered_complex() const { return source.get_filtered_complex(); }
    bool is_vineyard() const { return true; }
    auto fresh_worker() const { ++fresh_count; return source.fresh_worker(); }
  } counted{source};
  const std::vector<int> degree{0};
  const detail::Line_family family(std::vector{17, 11}, false);
  const detail::Slice_sweep sweep(counted, Numbered_family{family}, degree, true, 3);
  std::vector<int> visits(family.path_count(), 0);
  std::atomic<int> starts{0};
  sweep.for_each_path([&](auto& worker, const auto& path) {
    ++visits[path.index];
    if (!worker.worker.persistence_computation_is_initialized()) ++starts;
    sweep.for_each_bar(worker, path, [](auto, auto, auto) {});
  });
#if defined(GUDHI_USE_TBB) && defined(MULTIPERS_EXPECT_BLOCKED_SWEEP)
  constexpr int expected = 3;
#else
  constexpr int expected = 1;
#endif
  require(starts == expected && counted.fresh_count == expected, "Persistence is not private to each block");
  require(std::all_of(visits.begin(), visits.end(), [](int count) { return count == 1; }),
          "Sweep omitted or duplicated a path");
  bool propagated = false;
  try {
    sweep.for_each_path([&](auto&, const auto&) { throw std::runtime_error("callback failure"); });
  } catch (const std::runtime_error& error) {
    propagated = std::string(error.what()) == "callback failure";
  }
  require(propagated, "Sweep swallowed callback failure");
  require(!source.persistence_computation_is_initialized(), "Sweep mutated source after callback failure");
}

void verify() {
  verify_block_lifetimes();
  const std::vector<int> degrees{0, 1, 2, -1, 0};
  for (int parameters : {2, 3, 4}) {
    for (bool multi : {false, true}) {
      const auto complex = make_complex(14, 2, parameters, 4, multi);
      const mp::Slicer vine(complex, vine_factory);
      std::vector<int> shape(parameters, 3);
      shape.back() = 4;
      for (bool rank : {false, true})
        for (bool pad : {false, true})
          for (bool ignore_inf : {false, true}) {
            const auto expected = canonical(query(vine, shape, degrees, rank, 1, pad, ignore_inf));
            for (auto factory : factories) {
              const mp::Slicer slicer(complex, factory);
              for (int jobs : {1, 2, 3, 0, -1})
                require(canonical(query(slicer, shape, degrees, rank, jobs, pad, ignore_inf)) == expected,
                        "Exact signed measure mismatch");
              if (!rank) require(canonical(mp::compute_hilbert_signed_measure<int, int>(
                                     slicer, shape, degrees, pad, ignore_inf, false, 3)) == expected,
                                 "Dense / sparse Hilbert mismatch");
              require(!slicer.persistence_computation_is_initialized(), "Query changed source persistence");
            }
          }
      verify_barcodes(vine, detail::Line_family(shape, false));
      if (parameters == 2) verify_barcodes(vine, detail::Slice_path_family<2, int>({3, 4}));
      if (parameters == 3) verify_barcodes(vine, detail::Slice_path_family<3, int>({3, 2, 4}));
      if (parameters == 4) verify_barcodes(vine, detail::Slice_path_family<4, int>({2, 3, 2, 4}));
      const auto reference = mp::compute_rank_invariant<int, int>(vine, shape, degrees, true, 1);
      require(mp::compute_rank_invariant<int, int>(vine, shape, degrees, true, 3) == reference,
              "Dense rank tensor mismatch");
    }
  }
  const std::vector<std::vector<mp::Cell_id>> boundary{{}, {}, {0, 1}};
  const std::vector<mp::Chain_dimension> dimensions{0, 0, 1};
  const std::vector<Fil> grades{Fil{0, 1}, Fil{1, 0}, Fil{1, 1}};
  const mp::Slicer path(mp::complex_from_filtration_values<Fil>(boundary, dimensions, grades), vine_factory);
  const Measure known{{{0, 0, 1}, 1}, {{0, 1, 0}, 1}, {{0, 1, 1}, -1}};
  require(canonical(query(path, {3, 3}, {0}, false, 3)) == known, "Known two-vertex Hilbert measure mismatch");
  verify_barcodes(path, detail::Line_family(std::vector{3, 1}, false));
  verify_barcodes(path, detail::Line_family(std::vector{3, 0}, false));
  const double inf = std::numeric_limits<double>::infinity();
  const std::vector<Fil> infinite_grades{Fil{-inf, 0}, Fil{0, 0}, Fil{inf, 1}};
  const mp::Slicer infinite(mp::complex_from_filtration_values<Fil>(boundary, dimensions, infinite_grades), vine_factory);
  verify_barcodes(infinite, detail::Line_family(std::vector{4, 3}, false));
  verify_barcodes(infinite, detail::Slice_path_family<2, int>({3, 4}));
  const mp::Slicer empty;
  verify_barcodes(empty, detail::Line_family(std::vector{3, 0}, false));
  std::cerr << "PASS: exact measures, dense rank/Hilbert, path barcodes, multi-critical/ties/infinities, source isolation\n";
}

std::uint64_t fingerprint(const Measure& measure) {
  std::uint64_t hash = 14695981039346656037ULL;
  auto append = [&](int value) { hash = (hash ^ static_cast<std::uint32_t>(value)) * 1099511628211ULL; };
  for (const auto& [point, weight] : measure) {
    for (auto coordinate : point) append(coordinate);
    append(weight);
  }
  return hash;
}

void benchmark(int parameters, int dimension, int vertices, int extent, int jobs, int repeats, int selected_family) {
  const auto complex = make_complex(vertices, dimension, parameters, extent);
  const std::vector<int> shape(parameters, extent), degrees{0, 1, 2};
  const mp::Slicer vine(complex, vine_factory), matrix(complex, matrix_factory);
  const mp::Slicer cohomology(complex, mp::make_cohomology_persistence_backend);
  const std::array<const mp::Slicer*, 3> slicers{&vine, &matrix, &cohomology};
  for (bool rank : {false, true}) {
    if (selected_family >= 0 && selected_family != static_cast<int>(rank)) continue;
    const auto expected = canonical(query(vine, shape, degrees, rank, 1));
    const auto paths = rank ? (parameters == 2
        ? detail::Slice_path_family<2, int>({extent, extent}).path_count()
        : detail::Slice_path_family<3, int>({extent, extent, extent}).path_count())
        : detail::Line_family(shape, false).path_count();
    // Warm every combination; rotate measurement order. Comparison and hashing
    // are outside the timed interval. Write raw repetitions, not just a mean.
    for (int repeat = -1; repeat < repeats; ++repeat)
      for (int offset = 0; offset < 6; ++offset) {
        const int slot = (offset + repeat + 1) % 6;
        const auto backend = slot / 2;
        const int threads = slot % 2 ? jobs : 1;
        const auto start = std::chrono::steady_clock::now();
        const auto result = query(*slicers[backend], shape, degrees, rank, threads);
        const auto elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        const auto normalized = canonical(result);
        require(normalized == expected, "Timed query changed an exact invariant");
        if (repeat >= 0) std::cout << (rank ? "rank" : "hilbert") << ',' << parameters << ',' << dimension
            << ',' << vertices << ',' << extent << ',' << complex.num_cells() << ',' << paths << ','
            << backend_names[backend] << ',' << threads << ',' << repeat << ',' << elapsed << ','
            << normalized.size() << ',' << fingerprint(normalized) << '\n' << std::flush;
      }
  }
}

int main(int argc, char** argv) {
  try {
    bool verify_only = false, quick = false;
    int jobs = 4, repeats = 5, vertices = 60;
    int selected_parameters = 0, selected_dimension = 0, selected_extent = 0, selected_family = -1;
    for (int i = 1; i < argc; ++i) {
      const std::string argument = argv[i];
      if (argument == "--verify-only") verify_only = true;
      else if (argument == "--quick") quick = true;
      else if (i + 1 < argc && argument == "--jobs") jobs = std::stoi(argv[++i]);
      else if (i + 1 < argc && argument == "--repeats") repeats = std::stoi(argv[++i]);
      else if (i + 1 < argc && argument == "--vertices") vertices = std::stoi(argv[++i]);
      else if (i + 1 < argc && argument == "--parameters") selected_parameters = std::stoi(argv[++i]);
      else if (i + 1 < argc && argument == "--dimension") selected_dimension = std::stoi(argv[++i]);
      else if (i + 1 < argc && argument == "--extent") selected_extent = std::stoi(argv[++i]);
      else if (i + 1 < argc && argument == "--family") {
        const std::string family = argv[++i];
        require(family == "hilbert" || family == "rank", "Family must be hilbert or rank");
        selected_family = family == "rank";
      }
      else throw std::invalid_argument("Unknown/missing argument: " + argument);
    }
    require(jobs > 0 && repeats > 0 && vertices >= 3, "Jobs/repeats must be positive; vertices >= 3");
    require(selected_parameters == 0 || selected_parameters == 2 || selected_parameters == 3,
            "Benchmark parameters must be 2 or 3");
    require(selected_dimension >= 0 && selected_dimension <= 2 && selected_extent >= 0,
            "Dimension must be 1 or 2; extent must be positive");
    verify();
    if (verify_only) return 0;
    std::cerr << "hardware_threads=" << std::thread::hardware_concurrency() << ",seed=42,jobs=" << jobs << '\n';
    std::cout << std::fixed << std::setprecision(6)
              << "family,parameters,complex_dimension,vertices,extent,cells,paths,backend,jobs,repeat,elapsed_ms,atoms,fingerprint\n";
    for (int parameters : {2, 3})
      for (int dimension : {1, 2})
        for (int extent : (selected_extent ? std::vector{selected_extent} :
                           quick ? std::vector{8} : std::vector{8, 16})) {
          if (selected_parameters && selected_parameters != parameters) continue;
          if (selected_dimension && selected_dimension != dimension) continue;
          benchmark(parameters, dimension, vertices, extent, jobs, repeats, selected_family);
        }
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
