include("${CMAKE_CURRENT_LIST_DIR}/BackendHelpers.cmake")
multipers_create_backend(aida)
if(MULTIPERS_FEATURE_AIDA)
  set(_aida_sources "${CMAKE_SOURCE_DIR}/ext/AIDA/src")
  set(_aida_helpers "${_aida_sources}/aida_helpers.cpp")
  # Multipers ships no decomposition table: these patched headers shadow the checkout ones and
  # generate each one on first use (multipers/ext_interface/aida_decompositions.cpp).
  set(_aida_overlay_sources "${CMAKE_BINARY_DIR}/patched_ext/aida/ext/AIDA/src")
  set(_aida_patches "${MULTIPERS_EXT_PATCH_DIR}/aida_lazy_decompositions.patch")
  set(_aida_byproducts "")
  foreach(_header aida_decompose.hpp aida_decompose_impl.hpp aida_functions.hpp aida_interface_impl.hpp)
    list(APPEND _aida_byproducts "${_aida_overlay_sources}/${_header}")
  endforeach()
  if(MSVC)
    list(PREPEND _aida_patches "${MULTIPERS_EXT_PATCH_DIR}/aida_msvc.patch")
    set(_aida_sources "${_aida_overlay_sources}")
    set(_aida_helpers "${_aida_sources}/aida_helpers.cpp")
  endif()
  multipers_add_generated_patch_overlay(
    multipers_aida_overlay aida "${_aida_patches}"
    ext/AIDA MULTIPERS_AIDA_PATCH_OVERLAY_ROOT
    BYPRODUCTS ${_aida_byproducts}
  )
  add_library(
    multipers_aida_static
    STATIC
    "${_aida_helpers}"
    "${_aida_sources}/config.cpp"
    "${CMAKE_SOURCE_DIR}/ext/AIDA/src/option_parser.cpp"
    "${CMAKE_SOURCE_DIR}/multipers/ext_interface/aida_decompositions.cpp"
  )
  add_dependencies(multipers_aida_static multipers_aida_overlay)
  multipers_backend_depends(${MULTIPERS_BACKEND_TARGET} multipers_aida_overlay)
  if(MSVC)
    add_dependencies(multipers_aida_static multipers_pa_overlay)
  endif()
  target_include_directories(
    multipers_aida_static
    PUBLIC
      "${_aida_overlay_sources}"
      "${CMAKE_SOURCE_DIR}/ext/AIDA/include"
      "${CMAKE_SOURCE_DIR}/ext/AIDA/src"
      ${MULTIPERS_PA_INCLUDE_DIRS}
  )
  target_compile_definitions(multipers_aida_static PRIVATE "AIDA_VERSION=\"0.9.0\"")
  target_link_libraries(multipers_aida_static PUBLIC multipers::boost multipers::gmp multipers::openmp multipers::tbb)
  multipers_apply_common_build_flags(multipers_aida_static)
  if(NOT MSVC)
    target_compile_options(multipers_aida_static PRIVATE -w)
  endif()
  set_target_properties(multipers_aida_static PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
  target_link_libraries(${MULTIPERS_BACKEND_TARGET} INTERFACE multipers_aida_static)
  multipers_backend_include(
    ${MULTIPERS_BACKEND_TARGET}
    "${_aida_overlay_sources}"
    "${CMAKE_SOURCE_DIR}/ext/AIDA/include"
    "${CMAKE_SOURCE_DIR}/ext/AIDA/src"
    ${MULTIPERS_PA_INCLUDE_DIRS}
  )
endif()
