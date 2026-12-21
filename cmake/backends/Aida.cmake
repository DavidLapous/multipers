include("${CMAKE_CURRENT_LIST_DIR}/BackendHelpers.cmake")
multipers_create_backend(aida)
if(MULTIPERS_FEATURE_AIDA)
  set(_aida_sources "${CMAKE_SOURCE_DIR}/ext/AIDA/src")
  if(MSVC)
    multipers_add_generated_patch_overlay(
      multipers_aida_overlay aida "${MULTIPERS_EXT_PATCH_DIR}/aida_msvc.patch"
      ext/AIDA MULTIPERS_AIDA_PATCH_OVERLAY_ROOT
    )
    set(_aida_sources "${MULTIPERS_AIDA_PATCH_OVERLAY_ROOT}/ext/AIDA/src")
    set_source_files_properties("${_aida_sources}/aida_helpers.cpp" "${_aida_sources}/config.cpp" PROPERTIES GENERATED TRUE)
    install(DIRECTORY "${CMAKE_SOURCE_DIR}/ext/AIDA/lists_of_decompositions" DESTINATION multipers
            FILES_MATCHING PATTERN "transitions_reduced_*.bin")
  endif()
  add_library(
    multipers_aida_static
    STATIC
    "${_aida_sources}/aida_helpers.cpp"
    "${_aida_sources}/config.cpp"
    "${CMAKE_SOURCE_DIR}/ext/AIDA/src/option_parser.cpp"
  )
  if(MSVC)
    add_dependencies(multipers_aida_static multipers_aida_overlay multipers_pa_overlay)
  endif()
  target_include_directories(
    multipers_aida_static
    PUBLIC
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
    "${CMAKE_SOURCE_DIR}/ext/AIDA/include"
    "${CMAKE_SOURCE_DIR}/ext/AIDA/src"
    ${MULTIPERS_PA_INCLUDE_DIRS}
  )
endif()
