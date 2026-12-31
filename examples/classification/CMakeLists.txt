# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

add_executable(hailo-classify cpp/main.cpp)
et_component(hailo-classify)
target_include_directories(hailo-classify PRIVATE third_party)
if(NOT TARGET ExecuTorchHailo::backend_xnnpack OR NOT TARGET ExecuTorchHailo::kernels_optimized)
  message(FATAL_ERROR "The classifier requires ExecuTorch XNNPACK and optimized CPU kernels")
endif()
target_link_libraries(hailo-classify PRIVATE
  ExecuTorchHailo::delegate ExecuTorchHailo::backend_xnnpack ExecuTorchHailo::kernels_optimized)
install(TARGETS hailo-classify)
install(FILES third_party/LICENSE DESTINATION ${notices}/stb_image)
