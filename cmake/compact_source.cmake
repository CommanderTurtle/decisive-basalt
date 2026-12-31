# Run from the outer build directory. Only the local, pinned commit supplies source and server code.
cmake_minimum_required(VERSION 3.24)
set(_pin "bb4eb46e5720612379567355c40122a01b0a80a0")
set(_root "${CMAKE_CURRENT_BINARY_DIR}/compact")
set(_top CMakeLists.txt LICENSE THIRD_PARTY_LICENSES pyproject.toml uv.lock .github/workflows/release.yml)
set(_trees cmake include src serve data tools)

# The build, bin and .venv directories are outputs. Refuse a changed snapshot rather than restoring over it.
function(snapshot_hash root out)
  set(_files ${_top})
  foreach(_tree IN LISTS _trees)
    file(GLOB_RECURSE _entries RELATIVE "${root}" "${root}/${_tree}/*")
    list(APPEND _files ${_entries})
  endforeach()
  list(FILTER _files EXCLUDE REGEX "/__pycache__/")
  file(SHA256 "${CMAKE_CURRENT_LIST_FILE}" _manifest)
  foreach(_file IN LISTS _files)
    if(IS_SYMLINK "${root}/${_file}")
      message(FATAL_ERROR "basalt-compact: unexpected link at ${_file}")
    endif()
    file(SHA256 "${root}/${_file}" _sha)
    string(APPEND _manifest "${_sha} ${_file}\n")
  endforeach()
  string(SHA256 _hash "${_manifest}")
  set(${out} "${_hash}" PARENT_SCOPE)
endfunction()

file(LOCK "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/basalt-compact.lock" TIMEOUT 30)
foreach(_path "${_root}" "${_root}/build" "${_root}/bin" "${_root}/.venv" "${_root}/.basalt-compact")
  if(IS_SYMLINK "${_path}")
    message(FATAL_ERROR "basalt-compact: refusing link at ${_path}")
  endif()
endforeach()
if(EXISTS "${_root}")
  if(EXISTS "${_root}/.basalt-compact")
    file(READ "${_root}/.basalt-compact" _saved LIMIT 200)
    snapshot_hash("${_root}" _actual)
    if(_saved STREQUAL "${_pin}\n${_actual}\n")
      message(STATUS "basalt-compact: verified ${_pin}")
      return()
    endif()
  endif()
  message(FATAL_ERROR "basalt-compact: ${_root} is not an unchanged snapshot of ${_pin}; choose a fresh outer build directory")
endif()

find_package(Git REQUIRED)
set(_stage "${CMAKE_CURRENT_BINARY_DIR}/compact.tmp")
if(EXISTS "${_stage}" OR IS_SYMLINK "${_stage}")
  message(FATAL_ERROR "basalt-compact: ${_stage} already exists; choose a fresh outer build directory")
endif()
set(_archive "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/basalt-compact.tar")
if(EXISTS "${_archive}" OR IS_SYMLINK "${_archive}")
  message(FATAL_ERROR "basalt-compact: refusing to overwrite ${_archive}")
endif()
set(_paths ${_top} cmake include src serve data tools/vision tools/convert tools/migrations
    tools/audio_pack.py tools/tokenizer.py tools/model_file.py tools/resplit.py
    tools/gguf_reader.py tools/gguf_writer.py tools/ggufq.py
    ":(exclude)serve/tests" ":(exclude)cmake/git_stamp.cmake" ":(exclude)tools/convert/test*"
    ":(exclude)tools/migrations/test*")
foreach(_other deepseek41 ernie55 gemma4 glm5next hy4flash inkling2 qwen35)
  list(APPEND _paths ":(exclude)src/models/${_other}")
endforeach()
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env --unset=GIT_DIR --unset=GIT_WORK_TREE GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL=
          "${GIT_EXECUTABLE}" --no-replace-objects -c core.autocrlf=false -C "${CMAKE_CURRENT_LIST_DIR}/.."
          archive --format=tar "${_pin}" -- ${_paths}
  OUTPUT_FILE "${_archive}" RESULT_VARIABLE _rc)
if(NOT _rc EQUAL 0)
  file(REMOVE "${_archive}")
  message(FATAL_ERROR "basalt-compact: cannot archive ${_pin}. To fetch the snapshot, run git fetch --no-tags origin ${_pin} in the source checkout and retry.")
endif()
file(ARCHIVE_EXTRACT INPUT "${_archive}" DESTINATION "${_stage}")
file(REMOVE "${_archive}")

# The ordinary Git stamp would otherwise walk up into the outer checkout and label the binaries with its HEAD.
string(SUBSTRING "${_pin}" 0 10 _short)
file(CONFIGURE OUTPUT "${_stage}/cmake/git_stamp.cmake" @ONLY CONTENT [=[
file(CONFIGURE OUTPUT "${OUT}" CONTENT "#define BASALT_BENCH_GIT \"@_short@\"\n#define BASALT_BENCH_DIRTY 0\n")
]=])
snapshot_hash("${_stage}" _actual)
file(WRITE "${_stage}/.basalt-compact" "${_pin}\n${_actual}\n")
file(RENAME "${_stage}" "${_root}")
message(STATUS "basalt-compact: staged ${_pin} in ${_root}")
