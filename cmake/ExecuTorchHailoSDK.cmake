# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

# Leave the SDK's own targets intact. Its explicit -rpath flags bypass
# CMake's install-time path handling, even with CMAKE_SKIP_RPATH enabled.
function(_executorch_hailo_import_sdk)
  foreach(component IN ITEMS runtime threadpool backend_xnnpack kernels_optimized)
    if(TARGET executorch::${component})
      set(sdk_target executorch::${component})
      add_library(ExecuTorchHailo::${component} SHARED IMPORTED ${ARGN})
      foreach(prop IMPORTED_LOCATION INTERFACE_INCLUDE_DIRECTORIES
                   INTERFACE_COMPILE_DEFINITIONS INTERFACE_COMPILE_FEATURES
                   INTERFACE_LINK_OPTIONS)
        get_target_property(value ${sdk_target} ${prop})
        if(value)
          if(prop STREQUAL "INTERFACE_LINK_OPTIONS")
            list(FILTER value EXCLUDE REGEX "^LINKER:-rpath,")
          endif()
          set_property(TARGET ExecuTorchHailo::${component} PROPERTY ${prop} "${value}")
        endif()
      endforeach()
      if(component STREQUAL "backend_xnnpack" OR component STREQUAL "kernels_optimized")
        set_property(TARGET ExecuTorchHailo::${component} PROPERTY INTERFACE_LINK_LIBRARIES ExecuTorchHailo::runtime)
      endif()
    endif()
  endforeach()
  if(TARGET ExecuTorchHailo::threadpool)
    set_property(TARGET ExecuTorchHailo::runtime PROPERTY INTERFACE_LINK_LIBRARIES ExecuTorchHailo::threadpool)
  endif()
endfunction()
