# The second engine has its own project, target names, CUDA objects, server and Python environment.
set(BASALT_MODELS "qwen4exp;mistral5" CACHE STRING "Models for basalt-compact: qwen4exp, mistral5, museglimmer (semicolon list)")
option(BASALT_PYTHON_ENV "Build the compact server's .venv using its locked dependencies" ON)
if(NOT BASALT_MODELS MATCHES "^(qwen4exp|mistral5|museglimmer)(;(qwen4exp|mistral5|museglimmer))*$")
  message(FATAL_ERROR "basalt-compact: select a semicolon list from qwen4exp, mistral5, museglimmer with -DBASALT_MODELS")
endif()

set(_compact "${CMAKE_CURRENT_BINARY_DIR}/compact")
set(_compact_generator -G "${CMAKE_GENERATOR}")
if(CMAKE_GENERATOR_PLATFORM)
  list(APPEND _compact_generator -A "${CMAKE_GENERATOR_PLATFORM}")
endif()
if(CMAKE_GENERATOR_TOOLSET)
  list(APPEND _compact_generator -T "${CMAKE_GENERATOR_TOOLSET}")
endif()
if(NOT CMAKE_GENERATOR MATCHES "^Visual Studio")
  foreach(_key CMAKE_MAKE_PROGRAM CMAKE_C_COMPILER CMAKE_CXX_COMPILER CMAKE_CUDA_COMPILER CMAKE_CUDA_HOST_COMPILER)
    if(${_key})
      list(APPEND _compact_generator "-D${_key}=${${_key}}")
    endif()
  endforeach()
endif()

set(_compact_targets basalt basalt-vision basalt-bench)
if(BASALT_PYTHON_ENV)
  list(APPEND _compact_targets python_env)
endif()
add_custom_target(basalt-compact-configure
  COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_LIST_DIR}/compact_source.cmake"
  COMMAND "${CMAKE_COMMAND}" -S "${_compact}" -B "${_compact}/build" ${_compact_generator}
          "-DCMAKE_BUILD_TYPE=Release" "-DBUILD_TESTING=OFF" "-DBASALT_MODELS=${BASALT_MODELS}"
          "-DBASALT_PYTHON_ENV=${BASALT_PYTHON_ENV}" "-DBASALT_BIN_DIR=${_compact}/bin"
  USES_TERMINAL VERBATIM)
add_custom_target(basalt-compact
  COMMAND "${CMAKE_COMMAND}" --build "${_compact}/build" --config Release --target ${_compact_targets}
  USES_TERMINAL VERBATIM)
add_dependencies(basalt-compact basalt-compact-configure)
