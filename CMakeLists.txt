# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.28)
project(ExecuTorchHailo VERSION 0.1.0 LANGUAGES CXX)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
option(BUILD_DELEGATE "Build the Hailo delegate" ON)
option(BUILD_EXAMPLES "Enable all available examples by default" OFF)
option(BUILD_MINIMAL "Build the single-input example" ${BUILD_EXAMPLES})
option(BUILD_CLASSIFICATION "Build the image classifier" ${BUILD_EXAMPLES})
option(BUILD_WHISPER "Build the speech example and its CPU kernels" ${BUILD_EXAMPLES})
option(BUILD_TESTING "Build tests for the selected components" OFF)
include(CTest)
option(TEST_METADATA "Test the wire format with OpenSSL, including in SDK-free builds" ${BUILD_DELEGATE})

if((BUILD_MINIMAL OR BUILD_CLASSIFICATION) AND NOT BUILD_DELEGATE)
  message(FATAL_ERROR "The minimal and classification examples require BUILD_DELEGATE=ON")
endif()
if(BUILD_DELEGATE OR BUILD_WHISPER)
  find_package(executorch 1.7.0 EXACT CONFIG REQUIRED)
  if(NOT TARGET executorch::runtime)
    message(FATAL_ERROR "A shared ExecuTorch runtime is required")
  endif()
  get_target_property(kind executorch::runtime TYPE)
  if(NOT kind STREQUAL "SHARED_LIBRARY" OR NOT EXECUTORCH_BUILD_VERSION STREQUAL "1.7.0+cpu")
    message(FATAL_ERROR "Install the shared ExecuTorch CPU wheel with tools/bootstrap.sh")
  endif()
  include(cmake/ExecuTorchHailoSDK.cmake)
  # Make the CPU targets available to callers of add_subdirectory().
  _executorch_hailo_import_sdk(GLOBAL)
endif()

set(notices "${CMAKE_INSTALL_DATADIR}/executorch-hailo")
function(et_component target)
  # Python, dlopen and the installed CMake package use fixed library names.
  foreach(config IN LISTS CMAKE_BUILD_TYPE CMAKE_CONFIGURATION_TYPES)
    string(TOUPPER "${config}" suffix)
    set_property(TARGET ${target} PROPERTY ${suffix}_POSTFIX "")
  endforeach()
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_compile_options(${target} PRIVATE -fno-rtti -Wall -Wextra)
  target_compile_definitions(${target} PRIVATE ETH_SDK_VERSION="${EXECUTORCH_BUILD_VERSION}" ETH_VERSION="${PROJECT_VERSION}")
  target_link_libraries(${target} PRIVATE ExecuTorchHailo::runtime)
  set_target_properties(${target} PROPERTIES
    INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR};$ORIGIN/../lib/python3.12/site-packages/executorch/lib")
endfunction()

function(unit_test name)
  add_executable(test-${name} ${ARGN})
  target_compile_features(test-${name} PRIVATE cxx_std_17)
  target_compile_options(test-${name} PRIVATE -UNDEBUG)
  add_test(NAME ${name} COMMAND test-${name})
endfunction()

if(BUILD_DELEGATE OR (BUILD_TESTING AND TEST_METADATA))
  find_package(OpenSSL 3 REQUIRED COMPONENTS Crypto)
endif()
if(BUILD_DELEGATE)
  find_package(HailoRT 4.24.0 EXACT CONFIG REQUIRED)
  add_library(delegate SHARED native/delegate.cpp)
  add_library(ExecuTorchHailo::delegate ALIAS delegate)
  et_component(delegate)
  target_include_directories(delegate PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
  target_link_options(delegate PRIVATE LINKER:-z,defs
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/native/exports.map")
  set_property(TARGET delegate APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/native/exports.map")
  target_link_libraries(delegate
    INTERFACE $<BUILD_INTERFACE:ExecuTorchHailo::runtime>
    PRIVATE HailoRT::libhailort OpenSSL::Crypto)
  set_target_properties(delegate PROPERTIES
    OUTPUT_NAME executorch_hailo CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
    INSTALL_RPATH "$ORIGIN;$ORIGIN/python3.12/site-packages/executorch/lib")
  set(package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/ExecuTorchHailo")
  install(TARGETS delegate LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  configure_package_config_file(cmake/ExecuTorchHailoConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/ExecuTorchHailoConfig.cmake" INSTALL_DESTINATION ${package_dir}
    PATH_VARS CMAKE_INSTALL_LIBDIR CMAKE_INSTALL_INCLUDEDIR)
  write_basic_package_version_file(ExecuTorchHailoConfigVersion.cmake COMPATIBILITY ExactVersion)
  install(FILES cmake/ExecuTorchHailoSDK.cmake
    "${CMAKE_CURRENT_BINARY_DIR}/ExecuTorchHailoConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/ExecuTorchHailoConfigVersion.cmake" DESTINATION ${package_dir})
endif()

if(BUILD_TESTING)
  unit_test(transfer tests/transfer.cpp)
  target_include_directories(test-transfer PRIVATE native)
  unit_test(batch tests/batch.cpp)
  target_include_directories(test-batch PRIVATE native)
  if(TEST_METADATA)
    unit_test(metadata tests/metadata.cpp)
    target_include_directories(test-metadata PRIVATE native)
    target_link_libraries(test-metadata PRIVATE OpenSSL::Crypto)
  endif()
endif()

foreach(example minimal classification whisper)
  string(TOUPPER "${example}" flag)
  if(BUILD_${flag})
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/${example}/CMakeLists.txt")
      message(FATAL_ERROR "The ${example} example requires the full repository")
    endif()
    add_subdirectory(examples/${example})
  endif()
endforeach()
install(FILES THIRD_PARTY.md LICENSE DESTINATION ${notices})
