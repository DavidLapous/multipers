cmake_minimum_required(VERSION 3.27)
project(multipers_slice_sweep_benchmark LANGUAGES CXX)

# Build only the real header-only query kernel, independently of Python/backends.
get_filename_component(MULTIPERS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(GUDHI_SOURCE "${MULTIPERS_ROOT}/ext/gudhi-devel" CACHE PATH "Pinned GUDHI checkout")
set(EXTRA_INCLUDE_DIR "" CACHE PATH "Optional additional dependency headers")
set(SLICE_SWEEP_OVERLAY "" CACHE PATH "Optional patched GUDHI include root")
if(NOT EXISTS "${GUDHI_SOURCE}/src/Multi_persistence/include/gudhi/Multi_persistence/slice_sweep.h")
  message(FATAL_ERROR "Initialize ext/gudhi-devel before configuring")
endif()
find_package(TBB CONFIG REQUIRED COMPONENTS tbb)
find_package(Boost REQUIRED)
file(GLOB GUDHI_INCLUDES LIST_DIRECTORIES TRUE "${GUDHI_SOURCE}/src/*/include")

if(NOT SLICE_SWEEP_OVERLAY)
  find_package(Python REQUIRED COMPONENTS Interpreter)
  find_program(PATCH_EXECUTABLE patch REQUIRED)
  set(_header "src/Multi_persistence/include/gudhi/Multi_persistence/slice_sweep.h")
  set(_patch "${CMAKE_CURRENT_BINARY_DIR}/gudhi_slice_sweep_blocks.patch")
  set(_overlay "${CMAKE_CURRENT_BINARY_DIR}/generated_overlay")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${MULTIPERS_ROOT}/ext/patches/generate_ext_patches.py" "${GUDHI_SOURCE}/${_header}")
  execute_process(COMMAND "${Python_EXECUTABLE}" "${MULTIPERS_ROOT}/ext/patches/generate_ext_patches.py"
    gudhi_slice_sweep --source-root "${GUDHI_SOURCE}" --output "${_patch}"
    COMMAND_ERROR_IS_FATAL ANY)
  execute_process(COMMAND "${CMAKE_COMMAND}"
    "-DREPO_ROOT=${MULTIPERS_ROOT}" "-DOVERLAY_ROOT=${_overlay}"
    "-DLIBRARY_NAME=gudhi_slice_sweep" "-DLIBRARY_RELATIVE_ROOT=ext/gudhi-devel"
    "-DLIBRARY_SOURCE_ROOT=${GUDHI_SOURCE}" "-DPATCH_FILES=${_patch}"
    "-DPATCH_EXECUTABLE=${PATCH_EXECUTABLE}" "-DSTAMP_FILE=${_overlay}/ready.stamp"
    -P "${MULTIPERS_ROOT}/cmake/ApplyExtPatchOverlay.cmake"
    COMMAND_ERROR_IS_FATAL ANY)
  set(SLICE_SWEEP_OVERLAY "${_overlay}/ext/gudhi-devel/src/Multi_persistence/include")
endif()

function(add_sweep_executable name)
  add_executable(${name} slice_sweep.cpp)
  target_compile_features(${name} PRIVATE cxx_std_20)
  target_include_directories(${name} PRIVATE ${GUDHI_INCLUDES})
  if(EXTRA_INCLUDE_DIR)
    target_include_directories(${name} SYSTEM PRIVATE "${EXTRA_INCLUDE_DIR}")
  endif()
  target_link_libraries(${name} PRIVATE Boost::headers)
  if(MSVC)
    target_compile_options(${name} PRIVATE /bigobj /permissive- /EHsc /utf-8)
    target_compile_definitions(${name} PRIVATE NOMINMAX __TBB_NO_IMPLICIT_LINKAGE=1)
  else()
    target_compile_options(${name} PRIVATE -Wall -Wextra)
  endif()
endfunction()

enable_testing()
add_sweep_executable(slice_sweep_baseline)
target_compile_definitions(slice_sweep_baseline PRIVATE GUDHI_USE_TBB)
target_link_libraries(slice_sweep_baseline PRIVATE TBB::tbb)
add_test(NAME slice_sweep_baseline COMMAND slice_sweep_baseline --verify-only)
if(SLICE_SWEEP_OVERLAY)
  add_sweep_executable(slice_sweep_candidate)
  target_compile_definitions(slice_sweep_candidate PRIVATE GUDHI_USE_TBB)
  target_compile_definitions(slice_sweep_candidate PRIVATE MULTIPERS_EXPECT_BLOCKED_SWEEP)
  target_link_libraries(slice_sweep_candidate PRIVATE TBB::tbb)
  target_include_directories(slice_sweep_candidate BEFORE PRIVATE "${SLICE_SWEEP_OVERLAY}")
  add_test(NAME slice_sweep_candidate COMMAND slice_sweep_candidate --verify-only)
  add_sweep_executable(slice_sweep_no_tbb)
  target_include_directories(slice_sweep_no_tbb BEFORE PRIVATE "${SLICE_SWEEP_OVERLAY}")
  add_test(NAME slice_sweep_no_tbb COMMAND slice_sweep_no_tbb --verify-only)
endif()
