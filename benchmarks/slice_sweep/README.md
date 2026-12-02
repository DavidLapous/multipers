# Contiguous-block vineyard sweep

This benchmark compares the pinned, unmodified `Slice_sweep` with the
build-local overlay from `ext/patches/gudhi_slice_sweep_blocks.patch`. It times
the public sparse Hilbert and rank signed-measure queries, including grade
materialization, persistence, atom accumulation, and final merging.

The overlay partitions the existing path order into `min(paths, workers)`
balanced contiguous intervals. Every interval owns a fresh worker; its first
path initializes persistence and its remaining paths use vineyard updates.
Ordinary persistence dispatch is unchanged. The backend is always selected
explicitly; the scheduler never changes it automatically.

## Build and verify

Initialize only the required source checkout and provide a C++20 compiler,
CMake >= 3.27, Python >= 3.10, Boost headers (including Safe Numerics), oneTBB,
and the `patch` executable:

```sh
git submodule update --init ext/gudhi-devel
cmake -S benchmarks/slice_sweep -B build/slice_sweep -DCMAKE_BUILD_TYPE=Release
cmake --build build/slice_sweep --config Release --parallel 2
ctest --test-dir build/slice_sweep -C Release --output-on-failure
```

On Windows, use `patch.exe` from Git for Windows (`usr/bin`); the conda-forge
`patch` package is available only on Unix platforms. Git Bash supplies that
directory on `PATH`; PowerShell builds can add it explicitly.

Use `CMAKE_PREFIX_PATH` or a toolchain file for dependencies outside the default
search paths. `EXTRA_INCLUDE_DIR` can supply additional header-only dependencies;
`GUDHI_SOURCE` can select another source checkout. Configuration generates the
candidate overlay without editing that checkout. `SLICE_SWEEP_OVERLAY` can
instead point at an existing overlay's GUDHI include root.

There are three executables:

- `slice_sweep_baseline`: unmodified pinned headers, with TBB.
- `slice_sweep_candidate`: generated overlay, with TBB.
- `slice_sweep_no_tbb`: the same overlay compiled without `GUDHI_USE_TBB`.

CTest checks exact signed measures, complete nonzero-length path barcode
multisets, dense rank tensors, dense/sparse Hilbert agreement, two to four
parameters, ties, multiple corners, infinities, padding, negative/duplicate
degrees, uneven blocks, empty/single-path families, source isolation, and
exception propagation. A separate check forces several blocks onto one
physical thread and verifies that each still initializes its own persistence.
The two-vertex analytic Hilbert fixture is taken from the upstream invariant
tests. Bar identities and representative-cycle continuation across blocks are
outside this query contract.

In a configured native build, `multipers_check_gudhi_slice_sweep_patch` checks
this patch independently of optional external submodules. The repository-wide
patch-check target additionally depends on those other backends' refresh rules.

## Reproduce timings

On Windows with the Visual Studio generator, executables are under
`build/slice_sweep/Release/`; on single-configuration generators they are
directly under `build/slice_sweep/`.

Run each command with both executable names, preserving separate outputs:

```sh
slice_sweep_candidate --quick --jobs 4 --repeats 5 > candidate-quick.csv
slice_sweep_candidate --jobs 4 --repeats 7 --parameters 2 --dimension 2 --extent 512 --family hilbert > candidate-dense-lines.csv
slice_sweep_candidate --jobs 4 --repeats 5 --parameters 3 --dimension 2 --extent 12 --family rank > candidate-rank12.csv
```

The default is 60 vertices and seed 42. `--vertices` changes input size,
`--parameters` selects 2 or 3 parameters, `--dimension` selects a flag complex
of maximum dimension 1 or 2, and `--extent` selects equal grid extents.
Without filters, extents 8 and 16 are run; `--quick` runs only extent 8.
Homological degrees 0, 1 and 2 are queried together. Each configuration compares
vineyard RU, ordinary Matrix RU with the same unordered-set columns, and
GudhiCohomology, each with one worker and the requested worker count.

Each combination has one warmup, followed by the requested repetitions in
rotating order. Canonicalization, exact comparison with the serial vineyard
reference, and fingerprinting happen outside the timer. Raw timings and
canonical measure fingerprints are emitted as CSV; fingerprints are an audit
aid, not a replacement for the exact comparisons performed by the executable.

## Recorded results: 2026-12-02

Environment: Windows, Intel Core Ultra 7 155H (22 logical processors), MSVC
19.44.35228, Release, oneTBB 2023.1.0, Boost 1.91.0. Repository baseline:
`33d7d006d96b1df7240d52f8d2ed9d81de773f91`; pinned GUDHI:
`dda5b082bd9cd7f8c4bc255975d07f90b4d166d5`. The treatment is the overlay in
this working tree. Raw baseline and candidate observations, the normalized
patch digest, and environment metadata are retained in [results.json](results.json).

The table uses medians from the candidate executable. Its `jobs=1` path is the
unchanged serial vineyard implementation, making the speedup a same-run
comparison. The separate unmodified executable also ran all workloads with
matching exact results. No CPU affinity or frequency control was applied;
cross-executable timing drift is visible in the raw observations.

| Query | Parameters | Complex dimension | Extent | Cells | Paths | Serial vineyard ms | Blocked vineyard, 4 workers ms | Cohomology, 4 workers ms | Vineyard speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hilbert | 2 | 1 | 8 | 365 | 8 | 1.796 | 1.571 | 0.658 | 1.14x |
| Hilbert | 2 | 2 | 8 | 549 | 8 | 3.316 | 1.643 | 0.689 | 2.02x |
| Hilbert | 3 | 1 | 8 | 357 | 64 | 7.433 | 4.240 | 1.304 | 1.75x |
| Hilbert | 3 | 2 | 8 | 545 | 64 | 18.371 | 9.001 | 3.502 | 2.04x |
| Rank | 2 | 1 | 8 | 365 | 64 | 5.278 | 3.547 | 1.806 | 1.49x |
| Rank | 2 | 2 | 8 | 549 | 64 | 9.587 | 5.594 | 3.342 | 1.71x |
| Rank | 3 | 1 | 8 | 357 | 2304 | 284.186 | 105.999 | 59.895 | 2.68x |
| Rank | 3 | 2 | 8 | 545 | 2304 | 469.679 | 179.673 | 103.426 | 2.61x |
| Hilbert | 2 | 2 | 512 | 549 | 512 | 20.610 | 8.884 | 16.018 | 2.32x |
| Rank | 3 | 2 | 12 | 545 | 11232 | 1944.919 | 656.730 | 378.534 | 2.96x |

This supports the narrow claim that contiguous blocks can accelerate vineyard
queries. It also demonstrates a dense-line Hilbert case that beats ordinary
parallel cohomology. Cohomology remains faster on the coarse-grid and recorded
rank workloads; there is no universal winner.

## Applicability and limits

- Synthetic flag complexes cover two complex dimensions and several path
  counts, not the full distribution of Rips, image or minimal-presentation data.
- New blocks repeat initialization. Few paths, inexpensive updates, expensive
  initial reductions or uneven transition costs can reduce or reverse the gain.
- The number of blocks is currently tied to arena concurrency. More elaborate
  load balancing, swap-cost estimation and automatic backend selection are not
  part of this implementation.
- Shared immutable topology/grades are retained, but concurrent workers own
  separate persistence matrices. Peak memory and swap counts were not measured
  in this run. Use fewer jobs when memory is limiting.
- `n_jobs=1`, a single path, and builds without TBB retain sequential execution.
  `n_jobs<=0` uses the arena's automatic concurrency.
- This change affects rank/Hilbert sweeps. The separate module approximation
  and `persistence_on_lines` traversals retain their existing behavior.

The Windows native build passed with optional external interfaces and CGAL
disabled. The new Python job-count regression passed all 12 Matrix/Clement/Graph
cases; seven existing Hilbert/rank mathematical tests also passed. The sdist
was built and checked for the overlay patch and source header. Other platforms,
full optional-backend builds, wheel installation, and CI were not exercised.
