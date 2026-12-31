# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

add_executable(hailo-minimal main.cpp)
et_component(hailo-minimal)
target_link_libraries(hailo-minimal PRIVATE ExecuTorchHailo::delegate)
install(TARGETS hailo-minimal)
