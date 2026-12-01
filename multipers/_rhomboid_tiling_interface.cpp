#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <stdexcept>
#include <type_traits>
#include <vector>

#include "ext_interface/rhomboid_tiling_interface.hpp"

#if !MULTIPERS_DISABLE_RHOMBOID_TILING_INTERFACE
#include "ext_interface/nanobind_registry_runtime.hpp"
#endif

namespace nb = nanobind;
using namespace nb::literals;

#if !MULTIPERS_DISABLE_RHOMBOID_TILING_INTERFACE
namespace mprt {

nb::object rhomboid_tiling_to_slicer_for_target(nb::object target,
                                                const multipers::rhomboid_tiling_interface_input<int>& input,
                                                int k_max,
                                                int degree,
                                                bool verbose) {
  (void)multipers::nanobind_helpers::cast_slicer(target);
  auto complex = multipers::rhomboid_tiling_to_contiguous_slicer_interface<int>(input, k_max, degree, verbose);
  return multipers::nanobind_helpers::build_slicer_object_from_complex(target, std::move(complex));
}

}  // namespace mprt
#endif

NB_MODULE(_rhomboid_tiling_interface, m) {
  auto available = []() { return multipers::rhomboid_tiling_interface_available(); };
  m.def("_is_available", available);
  m.def("available", available);
  m.def("require", [available]() {
    if (!available()) {
      throw std::runtime_error(
          "rhomboid_tiling interface is not available in this build. Rebuild multipers with rhomboid_tiling support to "
          "enable this backend.");
    }
  });

  m.def(
      "rhomboid_tiling_to_slicer",
      [](nb::object slicer, nb::handle point_cloud, int k_max, int degree, bool verbose) {
#if MULTIPERS_DISABLE_RHOMBOID_TILING_INTERFACE
        throw std::runtime_error("rhomboid_tiling interface is disabled at compile time.");
#else
        multipers::rhomboid_tiling_interface_input<int> input;
        input.points = nb::cast<std::vector<std::vector<double> > >(point_cloud);
        return mprt::rhomboid_tiling_to_slicer_for_target(slicer, input, k_max, degree, verbose);
#endif
      },
      "slicer"_a,
      "point_cloud"_a,
      "k_max"_a,
      "degree"_a,
      "verbose"_a = false);
}
