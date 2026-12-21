include_guard(GLOBAL)

get_property(MULTIPERS_EXTENSION_TARGETS GLOBAL PROPERTY MULTIPERS_EXTENSION_TARGETS)
set(_multipers_install_targets multipers_core_shared ${MULTIPERS_EXTENSION_TARGETS})

if(WIN32 AND DEFINED MULTIPERS_WINDOWS_RUNTIME_DEP_SET)
  install(
    TARGETS ${_multipers_install_targets}
    RUNTIME_DEPENDENCY_SET ${MULTIPERS_WINDOWS_RUNTIME_DEP_SET}
    LIBRARY DESTINATION multipers
    RUNTIME DESTINATION multipers
    ARCHIVE DESTINATION multipers EXCLUDE_FROM_ALL
  )
else()
  install(
    TARGETS ${_multipers_install_targets}
    LIBRARY DESTINATION multipers
    RUNTIME DESTINATION multipers
    ARCHIVE DESTINATION multipers EXCLUDE_FROM_ALL
  )
endif()

if(WIN32 AND DEFINED MULTIPERS_WINDOWS_RUNTIME_DEP_SET)
  # System32 may contain a different tbb12.dll from the one we linked.
  get_target_property(_multipers_tbb_type TBB::tbb TYPE)
  if(_multipers_tbb_type STREQUAL "SHARED_LIBRARY")
    install(IMPORTED_RUNTIME_ARTIFACTS TBB::tbb RUNTIME DESTINATION multipers)
    list(APPEND MULTIPERS_WINDOWS_RUNTIME_DEP_DIRECTORIES "$<TARGET_FILE_DIR:TBB::tbb>")
  endif()
  foreach(_boost_target Boost::timer Boost::chrono)
    if(TARGET ${_boost_target})
      get_target_property(_boost_type ${_boost_target} TYPE)
      if(_boost_type STREQUAL "SHARED_LIBRARY")
        list(APPEND MULTIPERS_WINDOWS_RUNTIME_DEP_DIRECTORIES "$<TARGET_FILE_DIR:${_boost_target}>")
      endif()
    endif()
  endforeach()
  if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    # OpenMP can resolve to System32 on the build host. Package only the
    # toolchain's redistributable OpenMP runtime, leaving the CRT to Python.
    set(CMAKE_INSTALL_OPENMP_LIBRARIES TRUE)
    set(CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS_SKIP TRUE)
    include(InstallRequiredSystemLibraries)
    list(FILTER CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS INCLUDE REGEX "/vcomp[0-9]+[.]dll$")
    install(FILES ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS} DESTINATION multipers)
  endif()
  set(_multipers_runtime_dependency_install_args
    DESTINATION "multipers"
    PRE_EXCLUDE_REGEXES
      [=[python[0-9]+\.dll]=]
      [=[vcruntime.*\.dll]=]
      [=[msvcp.*\.dll]=]
      [=[ucrtbase\.dll]=]
      [=[concrt.*\.dll]=]
      [=[api-ms-win-.*]=]
      [=[ext-ms-.*]=]
    POST_EXCLUDE_REGEXES
      [=[.*[/\\][Ss][Yy][Ss][Tt][Ee][Mm]32[/\\]]=]
  )
  if(MULTIPERS_WINDOWS_RUNTIME_DEP_DIRECTORIES)
    list(APPEND _multipers_runtime_dependency_install_args
      DIRECTORIES ${MULTIPERS_WINDOWS_RUNTIME_DEP_DIRECTORIES}
    )
  endif()
  install(CODE [[
    if(POLICY CMP0207)
      cmake_policy(SET CMP0207 NEW)
    endif()
  ]])
  install(
    RUNTIME_DEPENDENCY_SET ${MULTIPERS_WINDOWS_RUNTIME_DEP_SET}
    ${_multipers_runtime_dependency_install_args}
  )
endif()
