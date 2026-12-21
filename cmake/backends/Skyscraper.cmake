include("${CMAKE_CURRENT_LIST_DIR}/BackendHelpers.cmake")
multipers_create_backend(skyscraper)
if(MULTIPERS_FEATURE_SKYSCRAPER)
  set(_skyscraper_core "${MULTIPERS_SKYSCRAPER_SOURCE_DIR}/src/skyscraper_core.cpp")
  if(MSVC)
    multipers_add_generated_patch_overlay(
      multipers_skyscraper_overlay skyscraper "${MULTIPERS_EXT_PATCH_DIR}/skyscraper_msvc.patch"
      ext/Skyscraper-Invariant MULTIPERS_SKYSCRAPER_PATCH_OVERLAY_ROOT
      SOURCE_ROOT "${MULTIPERS_SKYSCRAPER_SOURCE_DIR}"
    )
    set(_skyscraper_core "${MULTIPERS_SKYSCRAPER_PATCH_OVERLAY_ROOT}/ext/Skyscraper-Invariant/src/skyscraper_core.cpp")
    set_source_files_properties("${_skyscraper_core}" PROPERTIES GENERATED TRUE)
  endif()
  add_library(
    multipers_skyscraper_core
    STATIC
    "${_skyscraper_core}"
    "${MULTIPERS_SKYSCRAPER_SOURCE_DIR}/src/uni_b1.cpp"
    "${MULTIPERS_SKYSCRAPER_SOURCE_DIR}/src/hnf_at.cpp"
  )
  target_include_directories(
    multipers_skyscraper_core
    PUBLIC
      "${MULTIPERS_SKYSCRAPER_SOURCE_DIR}/include"
      ${MULTIPERS_PA_INCLUDE_DIRS}
  )
  target_link_libraries(multipers_skyscraper_core PUBLIC multipers::boost)
  multipers_backend_depends(multipers_skyscraper_core multipers_pa_overlay multipers_skyscraper_overlay)
  multipers_apply_common_build_flags(multipers_skyscraper_core)
  set_target_properties(multipers_skyscraper_core PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
  target_link_libraries(${MULTIPERS_BACKEND_TARGET} INTERFACE multipers_skyscraper_core)
  multipers_backend_include(
    ${MULTIPERS_BACKEND_TARGET}
    "${MULTIPERS_SKYSCRAPER_SOURCE_DIR}/include"
    ${MULTIPERS_PA_INCLUDE_DIRS}
  )
endif()
