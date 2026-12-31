# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.28)
project(VerifyHailo LANGUAGES CXX)
find_package(ExecuTorchHailo 0.1.0 EXACT CONFIG REQUIRED)
add_executable(verify-classifier classifier.cpp)
target_compile_features(verify-classifier PRIVATE cxx_std_17)
target_compile_options(verify-classifier PRIVATE -fno-rtti)
target_link_libraries(verify-classifier PRIVATE ExecuTorchHailo::delegate)
option(VERIFY_HYBRID "Link the CPU components for partial delegation" OFF)
if(VERIFY_HYBRID)
  target_link_libraries(verify-classifier PRIVATE
    ExecuTorchHailo::backend_xnnpack ExecuTorchHailo::kernels_optimized)
endif()
install(TARGETS verify-classifier)
