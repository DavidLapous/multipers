#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "ext_interface/persistence_algebra_interface.hpp"

#if !MULTIPERS_DISABLE_PERSISTENCE_ALGEBRA_INTERFACE
#include "ext_interface/nanobind_registry_runtime.hpp"
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace mppai {

#if !MULTIPERS_DISABLE_PERSISTENCE_ALGEBRA_INTERFACE

inline multipers::packed_morphism_columns packed_columns(
    nb::ndarray<nb::numpy, const std::uint64_t, nb::ndim<1>, nb::c_contig> indptr,
    nb::ndarray<nb::numpy, const std::uint32_t, nb::ndim<1>, nb::c_contig> indices) {
  return {indptr.data(), indices.data(), indptr.shape(0), indices.shape(0)};
}

#if MULTIPERS_HAS_PERSISTENCE_ALGEBRA_INTERFACE
inline nb::list cast_degrees(const std::vector<multipers::persistence_algebra_detail::pa_degree>& degrees) {
  nb::list out;
  for (const auto& degree : degrees) {
    out.append(nb::make_tuple(degree[0], degree[1]));
  }
  return out;
}

template <typename Matrix>
inline nb::list cast_columns(const Matrix& matrix) {
  nb::list out;
  for (int col = 0; col < matrix.get_num_cols(); ++col) {
    nb::list column;
    for (const auto row : matrix.column(col)) column.append(row);
    out.append(column);
  }
  return out;
}
#endif

inline nb::object minimal_presentation_for_target(nb::object target, int degree, bool full_resolution) {
  const auto& input = *multipers::nanobind_helpers::cast_slicer(target);
  auto complex = multipers::persistence_algebra_minpres_contiguous_interface(input, degree, full_resolution);
  return multipers::nanobind_helpers::build_slicer_object_from_complex(target, std::move(complex));
}

inline nb::object algebra_operation_for_target(nb::object source,
                                               nb::object target,
                                               nb::object owner,
                                               const multipers::packed_morphism_columns& columns,
                                               int degree,
                                               const std::string& op) {
  const auto& source_slicer = *multipers::nanobind_helpers::cast_slicer(source);
  const auto& target_slicer = *multipers::nanobind_helpers::cast_slicer(target);
  if (op == "kernel") {
    auto complex =
        multipers::persistence_algebra_kernel_contiguous_interface(source_slicer, target_slicer, columns, degree);
    return multipers::nanobind_helpers::build_slicer_object_from_complex(owner, std::move(complex));
  }
  if (op == "image") {
    auto complex =
        multipers::persistence_algebra_image_contiguous_interface(source_slicer, target_slicer, columns, degree);
    return multipers::nanobind_helpers::build_slicer_object_from_complex(owner, std::move(complex));
  }
  if (op == "cokernel") {
    auto complex =
        multipers::persistence_algebra_cokernel_contiguous_interface(source_slicer, target_slicer, columns, degree);
    return multipers::nanobind_helpers::build_slicer_object_from_complex(owner, std::move(complex));
  }
  if (op == "coimage") {
    auto complex =
        multipers::persistence_algebra_coimage_contiguous_interface(source_slicer, target_slicer, columns, degree);
    return multipers::nanobind_helpers::build_slicer_object_from_complex(owner, std::move(complex));
  }
  throw std::invalid_argument("Unknown Persistence-Algebra operation.");
}

#endif

}  // namespace mppai

NB_MODULE(_persistence_algebra_interface, m) {
  auto available = []() { return multipers::persistence_algebra_interface_available(); };
  m.def("_is_available", available);
  m.def("available", available);
  m.def("require", [available]() {
    if (!available()) {
      throw std::runtime_error(
          "Persistence-Algebra interface is not available in this build. Rebuild multipers with Persistence-Algebra "
          "support to enable this backend.");
    }
  });

  m.def(
      "_debug_degree_block",
      [](nb::object slicer, int degree, bool with_homology) {
        if (!multipers::persistence_algebra_interface_available()) {
          throw std::runtime_error("Persistence-Algebra interface is not available.");
        }
#if MULTIPERS_HAS_PERSISTENCE_ALGEBRA_INTERFACE
        const auto& input = *multipers::nanobind_helpers::cast_slicer(slicer);
        auto first = multipers::persistence_algebra_detail::build_boundary_matrix(input, degree);
        auto second = multipers::persistence_algebra_detail::build_boundary_matrix(input, degree + 1);
        auto first_sorted = first;
        first_sorted.sort_rows_lexicographically();
        const auto relation_row_permutation = first_sorted.sort_columns_lexicographically_with_output();
        auto second_aligned = second;
        second_aligned.permute_rows_graded(relation_row_permutation);
        second_aligned.sort_columns_lexicographically();
        second_aligned.sort_rows_lexicographically();

        // Graded kernels and presentation_of_submodule reduce the matrix they are called on:
        // record each matrix before it is consumed.
        nb::dict out;
        out["first_row_degrees"] = mppai::cast_degrees(first.row_degrees);
        out["first_col_degrees"] = mppai::cast_degrees(first.col_degrees);
        out["first_sorted_row_degrees"] = mppai::cast_degrees(first_sorted.row_degrees);
        out["first_sorted_col_degrees"] = mppai::cast_degrees(first_sorted.col_degrees);
        out["second_row_degrees"] = mppai::cast_degrees(second.row_degrees);
        out["second_col_degrees"] = mppai::cast_degrees(second.col_degrees);
        out["aligned_second_row_degrees"] = mppai::cast_degrees(second_aligned.row_degrees);
        out["aligned_second_col_degrees"] = mppai::cast_degrees(second_aligned.col_degrees);
        out["first_shapes"] = nb::make_tuple(first.get_num_rows(), first.get_num_cols());
        out["first_sorted_shapes"] = nb::make_tuple(first_sorted.get_num_rows(), first_sorted.get_num_cols());
        out["second_shapes"] = nb::make_tuple(second.get_num_rows(), second.get_num_cols());
        out["first_sorted_data"] = mppai::cast_columns(first_sorted);
        out["second_aligned_data"] = mppai::cast_columns(second_aligned);

        auto kernel = first_sorted.graded_kernel();
        out["kernel_row_degrees"] = mppai::cast_degrees(kernel.row_degrees);
        out["kernel_col_degrees"] = mppai::cast_degrees(kernel.col_degrees);
        out["kernel_shapes"] = nb::make_tuple(kernel.get_num_rows(), kernel.get_num_cols());
        out["kernel_data"] = mppai::cast_columns(kernel);

        auto ambient = multipers::persistence_algebra_detail::pa_matrix(0, kernel.get_num_rows());
        ambient.row_degrees = kernel.row_degrees;
        auto kernel_presentation = ambient.submodule_generated_by(kernel);
        auto kernel_for_pullback = kernel;
        auto image_in_kernel = kernel_for_pullback.inverse_image(ambient, second_aligned);
        out["image_in_kernel_row_degrees"] = mppai::cast_degrees(image_in_kernel.row_degrees);
        out["image_in_kernel_col_degrees"] = mppai::cast_degrees(image_in_kernel.col_degrees);
        out["image_in_kernel_shapes"] = nb::make_tuple(image_in_kernel.get_num_rows(), image_in_kernel.get_num_cols());
        out["image_in_kernel_data"] = mppai::cast_columns(image_in_kernel);
        auto quotient_presentation = kernel_presentation;
        quotient_presentation.quotient_by(image_in_kernel);
        auto image_submodule_presentation = image_in_kernel.presentation_of_submodule(kernel_presentation);
        out["kernel_presentation_row_degrees"] = mppai::cast_degrees(kernel_presentation.row_degrees);
        out["kernel_presentation_col_degrees"] = mppai::cast_degrees(kernel_presentation.col_degrees);
        out["kernel_presentation_shapes"] =
            nb::make_tuple(kernel_presentation.get_num_rows(), kernel_presentation.get_num_cols());
        out["kernel_presentation_data"] = mppai::cast_columns(kernel_presentation);
        out["image_submodule_presentation_row_degrees"] = mppai::cast_degrees(image_submodule_presentation.row_degrees);
        out["image_submodule_presentation_col_degrees"] = mppai::cast_degrees(image_submodule_presentation.col_degrees);
        out["image_submodule_presentation_shapes"] =
            nb::make_tuple(image_submodule_presentation.get_num_rows(), image_submodule_presentation.get_num_cols());
        out["image_submodule_presentation_data"] = mppai::cast_columns(image_submodule_presentation);
        out["quotient_presentation_row_degrees"] = mppai::cast_degrees(quotient_presentation.row_degrees);
        out["quotient_presentation_col_degrees"] = mppai::cast_degrees(quotient_presentation.col_degrees);
        out["quotient_presentation_shapes"] =
            nb::make_tuple(quotient_presentation.get_num_rows(), quotient_presentation.get_num_cols());
        out["quotient_presentation_data"] = mppai::cast_columns(quotient_presentation);
        if (with_homology) {
          // The former R2Sequence::get_homology: the kernel of the first boundary, quotiented by the second.
          auto homology = first.graded_kernel();
          second.sort_compatibly();
          homology.quotient_by(second);
          out["homology_row_degrees"] = mppai::cast_degrees(homology.row_degrees);
          out["homology_col_degrees"] = mppai::cast_degrees(homology.col_degrees);
          out["homology_shapes"] = nb::make_tuple(homology.get_num_rows(), homology.get_num_cols());
          out["homology_data"] = mppai::cast_columns(homology);
        }
        return out;
#else
        (void)slicer;
        (void)degree;
        (void)with_homology;
        throw std::runtime_error("Persistence-Algebra interface is not available.");
#endif
      },
      "slicer"_a,
      "degree"_a,
      "with_homology"_a = false);

  m.def(
      "algebra_operation",
      [](const std::string& op,
         nb::object source,
         nb::object target,
         nb::ndarray<nb::numpy, const std::uint64_t, nb::ndim<1>, nb::c_contig> column_indptr,
         nb::ndarray<nb::numpy, const std::uint32_t, nb::ndim<1>, nb::c_contig> row_indices,
         int degree) {
#if MULTIPERS_DISABLE_PERSISTENCE_ALGEBRA_INTERFACE
        (void)op;
        (void)source;
        (void)target;
        (void)column_indptr;
        (void)row_indices;
        (void)degree;
        throw std::runtime_error("Persistence-Algebra interface is disabled at compile time.");
#else
        auto columns = mppai::packed_columns(column_indptr, row_indices);
        if (!multipers::persistence_algebra_interface_available()) {
          throw std::runtime_error("Persistence-Algebra interface is not available.");
        }
        const bool source_owned = op == "kernel" || op == "coimage";
        nb::object owner = source_owned ? source : target;
        return mppai::algebra_operation_for_target(source, target, owner, columns, degree, op);
#endif
      },
      "op"_a,
      "source"_a,
      "target"_a,
      "column_indptr"_a,
      "row_indices"_a,
      "degree"_a);

  m.def(
      "minimal_presentation",
      [](nb::object slicer, int degree, bool full_resolution, bool use_clearing, bool use_chunk, bool verbose) {
        (void)use_clearing;
        (void)use_chunk;
        (void)verbose;
#if MULTIPERS_DISABLE_PERSISTENCE_ALGEBRA_INTERFACE
        (void)slicer;
        (void)degree;
        (void)full_resolution;
        throw std::runtime_error("Persistence-Algebra interface is disabled at compile time.");
#else
        if (!multipers::persistence_algebra_interface_available()) {
          throw std::runtime_error("Persistence-Algebra interface is not available.");
        }
        return mppai::minimal_presentation_for_target(slicer, degree, full_resolution);
#endif
      },
      "slicer"_a,
      "degree"_a,
      "full_resolution"_a = true,
      "use_clearing"_a = true,
      "use_chunk"_a = true,
      "verbose"_a = false);
}
