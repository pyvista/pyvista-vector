cmake_minimum_required(VERSION 3.16)
# Tracks the released version line for `find_package(pvvec 0.1)`. Runtime FFI
# compatibility is governed by exact equality on PVVEC_ABI_VERSION in pvvec.h.
project(pvvec VERSION 0.3.0 LANGUAGES CXX)

option(PVVEC_BUILD_TOOLS "Build the pvvec_cli standalone rendering tool" ON)
option(PVVEC_BUILD_TESTS "Build the C++ unit test suite" OFF)
option(PVVEC_BUILD_SHARED "Build a shared library (needed for the ctypes binding)" ON)
option(PVVEC_THREADS "Use std::thread workers for Z-buffer rasterization" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Export only symbols marked PVVEC_API.
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

set(PVVEC_SOURCES
  src/contour.cpp
  src/pdf_writer.cpp
  src/preview.cpp
  src/pvvec_api.cpp
  src/silhouette.cpp
  src/svg_writer.cpp
  src/vectorize.cpp
  src/zbuf.cpp
)

if(PVVEC_BUILD_SHARED)
  add_library(pvvec SHARED ${PVVEC_SOURCES})
  target_compile_definitions(pvvec PRIVATE PVVEC_BUILDING PUBLIC PVVEC_SHARED)
else()
  add_library(pvvec STATIC ${PVVEC_SOURCES})
endif()

add_library(pvvec::pvvec ALIAS pvvec)

target_include_directories(pvvec PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_include_directories(pvvec PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# Deterministic floating-point across x86_64, arm64, and WASM (no FMA contraction).
if(MSVC)
  target_compile_definitions(pvvec PRIVATE _CRT_SECURE_NO_WARNINGS)
  target_compile_options(pvvec PRIVATE /W4 /fp:precise)
else()
  target_compile_definitions(pvvec PRIVATE _FILE_OFFSET_BITS=64)
  target_compile_options(pvvec PRIVATE -Wall -Wextra -ffp-contract=off)
endif()

# Every extern "C" entry point is a function-try-block ending in catch(...).
# Emscripten disables exception catching unless -fwasm-exceptions is set.
if(EMSCRIPTEN)
  target_compile_options(pvvec PUBLIC -fwasm-exceptions)
  target_link_options(pvvec PUBLIC -fwasm-exceptions)
endif()

if(PVVEC_THREADS)
  find_package(Threads REQUIRED)
  target_link_libraries(pvvec PRIVATE Threads::Threads)
else()
  target_compile_definitions(pvvec PRIVATE PVVEC_NO_THREADS)
endif()

if(PVVEC_BUILD_TOOLS)
  add_executable(pvvec_cli tools/pvvec_cli.cpp)
  target_link_libraries(pvvec_cli PRIVATE pvvec)
  if(MSVC)
    target_compile_definitions(pvvec_cli PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_options(pvvec_cli PRIVATE /W4 /fp:precise)
  else()
    target_compile_options(pvvec_cli PRIVATE -Wall -Wextra -ffp-contract=off)
  endif()
endif()

if(PVVEC_BUILD_TESTS)
  include(CTest)
  enable_testing()

  add_executable(pvvec_cpp_tests tests/test_core.cpp)
  target_link_libraries(pvvec_cpp_tests PRIVATE pvvec)
  target_include_directories(pvvec_cpp_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  if(MSVC)
    target_compile_definitions(pvvec_cpp_tests PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_options(pvvec_cpp_tests PRIVATE /W4 /fp:precise)
  else()
    target_compile_options(pvvec_cpp_tests PRIVATE -Wall -Wextra -ffp-contract=off)
  endif()
  add_test(NAME pvvec_cpp_tests COMMAND pvvec_cpp_tests)
endif()

include(GNUInstallDirs)

set(PVVEC_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/pvvec")

install(TARGETS pvvec
        EXPORT pvvecTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(EXPORT pvvecTargets
        FILE pvvecTargets.cmake
        NAMESPACE pvvec::
        DESTINATION ${PVVEC_INSTALL_CMAKEDIR})

include(CMakePackageConfigHelpers)
configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/pvvecConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/pvvecConfig.cmake"
  INSTALL_DESTINATION "${PVVEC_INSTALL_CMAKEDIR}")
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/pvvecConfigVersion.cmake"
  COMPATIBILITY SameMajorVersion)

install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/pvvecConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/pvvecConfigVersion.cmake"
  DESTINATION "${PVVEC_INSTALL_CMAKEDIR}")
